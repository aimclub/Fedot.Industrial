from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest
from fedot import create_data

from benchmark.industrial.experiments.supervised_pilot import scalogram_comparison as comparison, training
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest
from benchmark.industrial.experiments.supervised_pilot.execution import read_record, write_record
from benchmark.industrial.experiments.supervised_pilot.protocol import TSC_VERSION, TSER_VERSION
from benchmark.industrial.experiments.supervised_pilot.recurrence import RecurrenceTransform
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.scalogram import ScalogramSpec
from benchmark.industrial.protocols.assets import AssetCorrupt


CLASSES = ('a', 'b')
RECIPE = dict(device='cpu', seed=42, learning_rate=.001, batch_size=4)
SPEC = ScalogramSpec((.075, .15, .25), comparison.WAVELETS)
PROB_A = {
    'recurrence_a': [.8, .4, .7, .2],
    'recurrence_b': [.5, .6, .3, .8],
    'cwt_a': [.2, .8, .4, .6],
    'cwt_b': [.4, .8, .9, .3],
}


@pytest.fixture
def panel():
    rows = np.arange(12)
    values = np.random.default_rng(42).standard_normal((12, 2, 12))
    return Panel('Synthetic', rows, values, np.asarray(['a', 'b'] * 6))


@pytest.fixture
def fold(panel):
    return ValidationFold(panel.take(tuple(range(8))), panel.take((11, 8, 10, 9)), (6, 7))


@pytest.fixture
def fake_branches(monkeypatch):
    calls = []

    def run(fit, score, epoch_validation, codec, spec, *, device, seed, learning_rate, batch_size):
        assert not hasattr(score, 'target')
        assert set(fit.rows).isdisjoint(score.rows)
        name = f"{'recurrence' if spec is None else 'cwt'}_{'a' if seed == 42 else 'b'}"
        calls.append((name, tuple(fit.rows), tuple(score.rows), epoch_validation, learning_rate, batch_size))
        p = np.array(PROB_A[name], dtype=np.float32)
        return dict(image_shape=(6, 5, 5) if spec is None else (6, 3, 12), seed=seed, trainable_parameters=42,
                    keys=score.rows.tolist(), classes=codec.classes, probabilities=np.column_stack((p, 1 - p)).tolist(),
                    training=dict(device=device, route='refit', optimizer_steps=1, fit_rows=fit.rows.tolist(),
                                  epoch_validation=epoch_validation))

    monkeypatch.setattr(comparison, '_predict_branch', run)
    return calls, run


def _seal(bundle, panel, folds, *, protocol=TSC_VERSION, official=False, checksum=None):
    development = bundle / panel.dataset / 'development'
    development.parent.mkdir()
    receipt = _write_role(development, panel, dict(role='development', classes=CLASSES,
                                                   development=panel.rows.tolist(), inner=folds))
    expected = digest(canonical_bytes(receipt))
    write_record(bundle / 'seal.json', dict(protocol=protocol, official_test_used=official,
                                            datasets=[dict(dataset=panel.dataset, development=checksum or expected)]))
    return expected


def test_joint_cli_pairs_both_singles_and_both_homogeneous_controls(panel, tmp_path, fake_branches):
    calls, _ = fake_branches
    folds = [
        dict(fit=tuple(range(8)), score=(11, 8, 10, 9), epoch_validation=(6, 7)),
        dict(fit=tuple(range(4, 12)), score=(3, 0, 2, 1), epoch_validation=(4, 5)),
    ]
    checksum = _seal(tmp_path, panel, folds)
    output = tmp_path / 'joint.json'
    base = ['--bundle', str(tmp_path), '--dataset', panel.dataset, '--device', 'cpu']
    assert comparison.main([*base, '--output', str(output), '--joint', '--fold-index', '1', '--fold-index', '0']) == 0
    report = read_record(output)
    assert report['official_test_used'] is False
    assert report['development_sha256'] == checksum
    assert report['classes'] == list(CLASSES)
    assert [row['fold_index'] for row in report['folds']] == [1, 0]
    assert len(calls) == 8
    for (row, group) in zip(report['folds'], (calls[:4], calls[4:])):
        selected = folds[row['fold_index']]
        assert row['score_keys'] == list(selected['score'])
        assert len({call[0] for call in group}) == 4
        assert {call[1:] for call in group} == {
            (selected['fit'], selected['score'], selected['epoch_validation'], report['learning_rate'],
             report['batch_size'])}
        assert {key: branch['seed'] for key, branch in row['branches'].items()} == {
            'recurrence_a': 42, 'recurrence_b': 43, 'cwt_a': 42, 'cwt_b': 43}
        expected = dict(recurrence=('recurrence_a',), cwt=('cwt_b',), joint=('recurrence_a', 'cwt_b'),
                        recurrence_pair=('recurrence_a', 'recurrence_b'), cwt_pair=('cwt_a', 'cwt_b'))
        assert row['results'].keys() == expected.keys()
        for name, members in expected.items():
            arm = row['results'][name]
            assert arm['branches'] == list(members)
            p = np.mean([PROB_A[member] for member in members], axis=0)
            np.testing.assert_allclose(arm['probabilities'], np.column_stack((p, 1 - p)), atol=1e-7)
            saved = np.asarray([row['branches'][member]['probabilities'] for member in members], dtype=np.float32)
            np.testing.assert_array_equal(arm['probabilities'], saved.mean(axis=0))
            assert arm['log_loss'] == pytest.approx(-np.log([1 - p[0], p[1], p[2], 1 - p[3]]).mean())
            score = np.mean((p >= .5) == [False, True, True, False])
            assert arm['accuracy'] == arm['balanced_accuracy'] == score
            assert arm['trainable_parameters'] == 42 * len(members)

    invalid = tmp_path / 'invalid.json'
    with pytest.raises(ValueError, match='valid TRAIN fold indices'):
        comparison.main([*base, '--output', str(invalid), '--joint', '--fold-index', '1', '--fold-index', '1'])
    with pytest.raises(ValueError, match='named dataset'):
        comparison.main([*base, '--output', str(invalid), '--joint', '--dataset', 'Other'])
    assert len(calls) == 8
    assert not invalid.exists()

    calls.clear()
    legacy = tmp_path / 'legacy.json'
    assert comparison.main([*base, '--output', str(legacy)]) == 0
    single = read_record(legacy)
    assert set(single['results']) == {'recurrence', 'cwt_morlet', 'cwt_multifamily'}
    assert all(single[key] == report[key] for key in ('training_policy', 'learning_rate', 'batch_size'))
    assert len(calls) == 3 and {call[2] for call in calls} == {folds[0]['score']}


@pytest.mark.parametrize(('protocol', 'official'), [(TSER_VERSION, False), (TSC_VERSION, True)])
def test_comparison_refuses_other_seals_before_opening_development(panel, tmp_path, monkeypatch, protocol, official):
    _seal(tmp_path, panel, [], protocol=protocol, official=official)
    monkeypatch.setattr(comparison, 'read_development', lambda *_: pytest.fail('development must stay closed'))
    with pytest.raises(ValueError, match='TRAIN-only classification bundle'):
        comparison._sealed_development(tmp_path, panel.dataset)


def test_comparison_uses_development_digest_from_the_seal(panel, tmp_path):
    _seal(tmp_path, panel, [], checksum='0' * 64)
    with pytest.raises(AssetCorrupt, match='SHA-256'):
        comparison._sealed_development(tmp_path, panel.dataset)


@pytest.mark.parametrize('first_class', ['a', 'NA'])
def test_recurrence_control_encodes_fedot_prepared_panels(fold, monkeypatch, first_class):
    fit_panel = replace(fold.fit, target=np.where(fold.fit.target == 'a', first_class, 'b'))
    fit_target = comparison.LabelCodec((first_class, 'b')).encode(fit_panel.target)
    score = comparison.ImageInput(fold.score.rows, fold.score.features)
    prepared = create_data(fit_panel.features, target=fit_target, task='classification', data_type='ts',
                           use_cache=False)
    prepared_score = create_data(score.features, from_data=prepared, use_cache=False)
    expected = RecurrenceTransform(True, *prepared.features.shape[1:])
    calls = []

    class ObservedTransform(RecurrenceTransform):
        def transform(self, features):
            calls.append(np.asarray(features).copy())
            return super().transform(features)

    monkeypatch.setattr(comparison, 'RecurrenceTransform', ObservedTransform)
    fit, predict, shape = comparison._images(fit_panel, score, fold.epoch_validation, spec=None, fit_target=fit_target)
    assert len(fit) == len(fit_panel.rows)
    assert len(calls) == 2 and all(value.dtype == np.float32 for value in calls)
    np.testing.assert_array_equal(calls[0], prepared.features)
    np.testing.assert_array_equal(calls[1], prepared_score.features)
    np.testing.assert_array_equal(fit, expected.transform(prepared.features))
    np.testing.assert_array_equal(predict, expected.transform(prepared_score.features))
    assert shape == expected.layout.image_shape


def test_both_modes_reject_invalid_roles_before_training(panel, fold, fake_branches):
    calls, _ = fake_branches
    for invalid in (replace(fold, score=panel.take((7, 8, 10, 9))),
                    replace(fold, score=panel.take((11, 8, 10, 8))),
                    replace(fold, score=replace(fold.score, dataset='Other')),
                    replace(fold, epoch_validation=(6, 6)),
                    replace(fold, epoch_validation=(6, 11))):
        for compare in (comparison._evaluate, comparison.compare_joint):
            with pytest.raises(ValueError, match='disjoint TRAIN fit and score'):
                compare(invalid, CLASSES, SPEC, **RECIPE)
    for compare in (comparison._evaluate, comparison.compare_joint):
        with pytest.raises(ValueError, match='epoch selection roles'):
            compare(replace(fold, epoch_validation=(4, 6)), CLASSES, SPEC, **RECIPE)
        with pytest.raises(ValueError, match='integer object keys'):
            compare(replace(fold, score=replace(fold.score, rows=np.array([8.1, 8.9, 10., 11.]))),
                    CLASSES, SPEC, **RECIPE)
    assert not calls


def test_single_rejects_missing_score_class(fold, fake_branches):
    score = replace(fold.score, target=np.array(['a'] * 4))
    with pytest.raises(ValueError, match='Score rows'):
        comparison._evaluate(replace(fold, score=score), CLASSES, SPEC, **RECIPE)


def test_single_comparison_rejects_cached_fit_without_writing_training_times(
        panel, fold, tmp_path, fake_branches, monkeypatch):
    _, run = fake_branches
    output = tmp_path / 'single.json'
    monkeypatch.setattr(comparison, '_sealed_development', lambda *_: (panel, dict(classes=CLASSES), 'mock'))
    monkeypatch.setattr(comparison, '_folds', lambda *_: (fold,))

    def cached(*args, **kwargs):
        row = run(*args, **kwargs)
        row['training'].update(route='exact', optimizer_steps=0)
        return row

    monkeypatch.setattr(comparison, '_predict_branch', cached)
    with pytest.raises(ValueError, match='Single comparison requires a fresh fit'):
        comparison.main(['--bundle', str(tmp_path), '--dataset', panel.dataset,
                         '--device', 'cpu', '--output', str(output)])
    assert not output.exists()


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('keys', [9, 10, 8, 11], 'object order'),
    ('classes', CLASSES[::-1], 'class order'),
    ('trainable_parameters', 41, 'trainable parameters'),
    ('probabilities', [[.7, .4]] * 4, 'normalized probabilities'),
    ('route', 'exact', 'fresh fit'),
])
def test_joint_rejects_unpaired_results(field, value, error, fold, fake_branches, monkeypatch):
    _, run = fake_branches

    def corrupt(*args, **kwargs):
        row = run(*args, **kwargs)
        if args[4] is not None:
            target = row['training'] if field == 'route' else row
            target[field] = value
        return row

    monkeypatch.setattr(comparison, '_predict_branch', corrupt)
    with pytest.raises(ValueError, match=error):
        comparison.compare_joint(fold, CLASSES, SPEC, **RECIPE)
    if field != 'trainable_parameters':
        with pytest.raises(ValueError, match=error):
            comparison._evaluate(fold, CLASSES, SPEC, **RECIPE)


def test_cwt_preparation_does_not_fit_on_epoch_validation_or_score(fold):
    score = comparison.ImageInput(fold.score.rows, fold.score.features)
    fit_target = comparison.LabelCodec(CLASSES).encode(fold.fit.target)
    fit, _, _ = comparison._images(fold.fit, score, fold.epoch_validation, SPEC, fit_target=fit_target)
    changed = replace(fold.fit, features=fold.fit.features.copy())
    changed.features[-2:] *= 100
    different, _, _ = comparison._images(changed, replace(score, features=score.features * 100),
                                         fold.epoch_validation, SPEC, fit_target=fit_target)
    np.testing.assert_array_equal(fit[:-2], different[:-2])
    assert not np.array_equal(fit[-2:], different[-2:])


def test_joint_uses_real_cnn_capacity_and_split_on_small_cpu_fixture(fold, monkeypatch):
    policy = replace(training.training_policy(), min_epochs=1, max_epochs=1, cnn_blocks=(4,), cnn_projection=4)
    monkeypatch.setattr(training, 'training_policy', lambda: policy)
    monkeypatch.setattr(training, '_TRAINED', OrderedDict())
    report = comparison.compare_joint(fold, CLASSES, SPEC, **RECIPE)
    counts = {row['trainable_parameters'] for row in report['branches'].values()}
    assert len(counts) == 1 and min(counts) > 0
    assert all(row['training']['optimizer_steps'] == 2 for row in report['branches'].values())
    assert all(row['training']['selected_epoch'] == 1 for row in report['branches'].values())
