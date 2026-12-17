import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_views_execution as execution
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.paper_views import BRANCHES, fixed_design, paired_fold


CLASSES = ('a', 'b')
ROWS = (17, 3)
LABELS = (0, 1)


def _branch(probabilities=((.8, .2), (.3, .7)), *, seed=42):
    return dict(keys=ROWS, classes=CLASSES, probabilities=probabilities,
                trainable_parameters=123, image_shape=(3, 10, 4), seed=seed,
                preparation_seconds=.2, training_seconds=1.5, prediction_seconds=.1)


def _library():
    return {name: _branch() for name in BRANCHES}


def _plan():
    return execution.Plan('Tiny', 'a' * 64, 'b' * 64, 'c' * 64, 'd' * 64, 42, 'cpu')


def test_frozen_design_has_both_seed_orientations_and_controls():
    arms, contrasts = fixed_design()
    assert arms['mixed_rc'] == ('recurrence_a', 'cwt_b')
    assert arms['mixed_cr'] == ('cwt_a', 'recurrence_b')
    for candidate in ('mixed_rc', 'mixed_cr'):
        controls = [reference for qid, arm, reference in contrasts if qid == 'Q-CWT' and arm == candidate]
        assert set(controls) == {'recurrence_pair', 'cwt_pair', *arms[candidate]}
    q_views = [(arm, reference) for qid, arm, reference in contrasts if qid == 'Q-VIEWS']
    assert len(q_views) == 12
    assert ('raw+table+cwt_a', 'raw+table') in q_views


def test_paired_metrics_and_error_overlap_are_computed_on_common_rows():
    library = _library()
    library['recurrence_a'] = _branch(((.9, .1), (.6, .4)))
    library['recurrence_b'] = _branch(((.9, .1), (.6, .4)), seed=43)
    library['cwt_b'] = _branch(((.35, .65), (.1, .9)), seed=43)
    report = paired_fold(ROWS, CLASSES, LABELS, library, {})
    mixed, recurrence = (report['arms'][name] for name in ('mixed_rc', 'recurrence_pair'))
    np.testing.assert_allclose(mixed['probabilities'], [[.625, .375], [.35, .65]])
    assert mixed['trainable_parameters'] == recurrence['trainable_parameters'] == 246
    assert mixed['serial_branch_seconds']['training_seconds'] == 3.
    assert mixed['accuracy'] == mixed['balanced_accuracy'] == 1
    assert mixed['log_loss'] == pytest.approx(-np.log(.625 * .65) / 2)
    assert 'probabilities' in report['branches']['recurrence_a']
    contrast = next(row for row in report['contrasts']
                    if (row['candidate'], row['reference']) == ('mixed_rc', 'recurrence_pair'))
    assert contrast['delta']['accuracy'] == .5
    assert contrast['delta']['log_loss'] < 0
    assert (contrast['paired_rows'], contrast['both_wrong'], contrast['candidate_only_wrong'],
            contrast['reference_only_wrong'], contrast['disagreement']) == (2, 0, 0, 1, 1)


@pytest.mark.parametrize('name', ['raw', 'recurrence_a', 'cwt_b'])
def test_branch_dispatch_uses_fixed_recipe_and_requires_fresh_fit(name, monkeypatch):
    from benchmark.industrial.experiments.supervised_pilot import scalogram_comparison as images, training

    fit = Panel('Tiny', np.array((1, 2)), np.zeros((2, 1, 8)), np.array(CLASSES))
    score = images.ImageInput(np.array(ROWS), np.zeros((2, 1, 8)))
    fold = SimpleNamespace(fit=fit, score=score, epoch_validation=(1,))
    codec = training.LabelCodec(CLASSES)
    seed = 43 if name == 'cwt_b' else 42
    seen = []

    def fake_fit(train, unlabelled, validation, label_codec, *spec, **recipe):
        assert train is fit and validation == (1,) and label_codec is codec
        assert not hasattr(unlabelled, 'target')
        assert recipe == dict(seed=seed, device='cpu', learning_rate=training.training_policy().learning_rates[0],
                              batch_size=training.training_policy().batches[1])
        assert len(spec) == (0 if name == 'raw' else 1)
        if name == 'cwt_b':
            assert spec[0].wavelets == images.WAVELETS
        elif spec:
            assert spec[0] is None
        seen.append(name)
        return {**_branch(seed=seed), 'training': dict(device='cpu', route='refit', optimizer_steps=1,
                                                       fit_rows=(1, 2), epoch_validation=(1,))}

    monkeypatch.setattr(images, '_predict_branch', fake_fit)
    monkeypatch.setattr(execution, '_fit_raw', fake_fit)
    row = execution._fit_branch(name, fold, codec, seed=seed, device='cpu')
    assert seen == [name] and row['device'] == 'cpu'


def test_table_standardization_only_uses_fit_rows(monkeypatch):
    from sklearn.linear_model import LogisticRegression
    from benchmark.industrial.experiments.supervised_pilot import recurrence, training

    fit = Panel('Tiny', np.array((1, 2)), np.array([[[1., 3.]], [[3., 7.]]]), np.array(CLASSES))
    score = SimpleNamespace(features=np.array([[[101., 205.]], [[103., 207.]]]))
    codec = training.LabelCodec(CLASSES)
    monkeypatch.setattr(recurrence.RecurrenceTransform, 'transform', lambda _, x: x[:, 0])

    def fake_fit(model, x, y):
        np.testing.assert_array_equal(x, [[-1., -1.], [1., 1.]])
        np.testing.assert_array_equal(y, [0, 1])
        model.classes_, model.coef_, model.intercept_ = np.arange(2), np.ones((1, 2)), np.zeros(1)

    def fake_predict(model, x):
        np.testing.assert_allclose(x, [[99., 100.], [101., 101.]])
        return np.array([[.9, .1], [.2, .8]])

    monkeypatch.setattr(LogisticRegression, 'fit', fake_fit)
    monkeypatch.setattr(LogisticRegression, 'predict_proba', fake_predict)
    result = execution._fit_table(fit, score, codec, 42)
    assert result['trainable_parameters'] == 3 and result['device'] == 'cpu'


def test_raw_receives_time_tensor_and_explicit_device(monkeypatch):
    from benchmark.industrial.experiments.supervised_pilot import training

    fit = Panel('Tiny', np.array((1, 2)), np.zeros((2, 1, 8)), np.array(CLASSES))
    score = SimpleNamespace(features=np.ones((2, 1, 8)))

    class FakeRaw:
        def __init__(self, family, params):
            assert family == 'tsc_resnet' and params['device'] == 'cpu'
            assert (params['channels'], params['length'], params['batch_size']) == (1, 8, 32)
            parameter = SimpleNamespace(numel=lambda: 4, requires_grad=True)
            self.model = SimpleNamespace(parameters=lambda: [parameter])
            self.trace = {}

        def fit(self, keys, features, labels, config):
            assert keys == (1, 2) and config['epoch_validation'] == (1,)
            assert features is fit.features and labels.tolist() == [0, 1]

        def predict_proba(self, features):
            assert features is score.features
            return np.array([[.9, .1], [.2, .8]])

    monkeypatch.setattr(training, 'NeuralClassifier', FakeRaw)
    result = execution._fit_raw(fit, score, (1,), training.LabelCodec(CLASSES),
                                seed=42, device='cpu', learning_rate=.001, batch_size=32)
    assert result['trainable_parameters'] == 4 and result['probabilities'][1] == [.2, .8]


def test_failed_branch_never_switches_view_or_hides_missing_comparisons():
    library = _library()
    del library['cwt_b']
    report = paired_fold(ROWS, CLASSES, LABELS, library, {'cwt_b': {'kind': 'TimeoutError'}})
    assert report['arms']['mixed_rc'] == {'branches': ('recurrence_a', 'cwt_b'), 'missing': ('cwt_b',)}
    assert report['arms']['mixed_cr']['accuracy'] == 1
    assert report['arms']['recurrence_pair']['accuracy'] == 1
    row = next(item for item in report['contrasts'] if item['candidate'] == 'mixed_rc')
    assert row['missing'] == ('mixed_rc',) and row['paired_rows'] == 0
    assert 'delta' not in row


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('keys', ROWS[::-1], 'rows or class order'),
    ('classes', CLASSES[::-1], 'rows or class order'),
    ('probabilities', ((np.nan, .1), (.2, .8)), 'normalized'),
    ('probabilities', ((.6, .6), (.2, .8)), 'normalized'),
    ('probabilities', ((1.2, -.2), (.2, .8)), 'normalized'),
    ('trainable_parameters', 0, 'positive trainable'),
    ('trainable_parameters', 125, 'match input planes'),
    ('image_shape', (1, 3, 4), 'match input planes'),
])
def test_branch_contract_rejects_mismatched_metadata(field, value, error):
    library = _library()
    library['cwt_a'][field] = value
    with pytest.raises(ValueError, match=error):
        paired_fold(ROWS, CLASSES, LABELS, library, {})


def test_invalid_fold_and_branch_missingness_are_rejected():
    with pytest.raises(ValueError, match='unique fold keys'):
        paired_fold((17, 17), CLASSES, LABELS, _library(), {})
    with pytest.raises(ValueError, match='one result or failure'):
        paired_fold(ROWS, CLASSES, LABELS, _library(), {'raw': {}})


@pytest.mark.parametrize('bad', [
    {'seed': True}, {'seed': 2**32 - 1}, {'runtime_sha256': 'x' * 64}, {'device': 'cuda'}, {'dataset': ' '},
])
def test_plan_rejects_invalid_identities_and_pins_design(bad):
    plan = _plan()
    with pytest.raises(ValueError, match='sealed TRAIN'):
        replace(plan, **bad)
    assert plan.key != replace(plan, seed=3).key
    assert plan.record()['branches']['cwt_b'] == 43


@pytest.fixture
def sealed_fixture(monkeypatch, tmp_path):
    from benchmark.industrial.experiments.supervised_pilot import data, search_journal

    rows = (21, 22, 23, 24, *ROWS)
    samples = np.arange(len(rows) * 8, dtype=float).reshape(len(rows), 1, 8)
    panel = Panel('Tiny', np.array(rows), samples, np.array(('a', 'b', 'a', 'b', *CLASSES)))
    description = dict(role='development', classes=CLASSES, development=rows,
                       train_sha256='a' * 64, split_sha256='b' * 64,
                       inner=[dict(fit=rows[:4], epoch_fit=rows[:2], epoch_validation=rows[2:4], score=ROWS)])
    development = tmp_path / 'development'
    receipt = data._write_role(development, panel, description)
    plan = replace(_plan(), development_sha256=data.digest(data.canonical_bytes(receipt)))
    monkeypatch.setattr(search_journal, 'runtime_revision', lambda: plan.runtime_sha256)
    return plan, development


def test_runner_opens_only_sealed_development_and_blinds_scoring_target(monkeypatch, sealed_fixture):
    plan, development = sealed_fixture
    seen = []

    def fake_branch(name, fold, codec, *, seed, device):
        assert tuple(fold.fit.rows) == (21, 22, 23, 24)
        assert tuple(fold.score.rows) == ROWS
        assert fold.epoch_validation == (23, 24)
        assert not hasattr(fold.score, 'target')
        assert codec.classes == CLASSES and device == 'cpu'
        seen.append((name, seed))
        if name == 'cwt_b':
            raise TimeoutError('synthetic timeout')
        return _branch(seed=seed)

    monkeypatch.setattr(execution, '_fit_branch', fake_branch)
    report = execution.run_on_development(plan, plan.key, development)
    assert seen == [(name, 43 if name.endswith('_b') else 42) for name in BRANCHES]
    assert report['folds'][0]['failures']['cwt_b']['reason'] == 'synthetic timeout'
    assert report['folds'][0]['arms']['mixed_rc']['missing'] == ('cwt_b',)
    assert report['folds'][0]['arms']['mixed_cr']['missing'] == ()
    assert not report['plan']['official_test_used']
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('changed', ['plan', 'split', 'role', 'epoch'])
def test_runner_rejects_invalid_link_before_training(changed, monkeypatch, sealed_fixture):
    plan, development = sealed_fixture
    key = plan.key
    message = ''
    if changed == 'plan':
        key, message = '0' * 64, 'runtime must be frozen'
    elif changed == 'split':
        plan = replace(plan, split_sha256='e' * 64)
        key, message = plan.key, 'TRAIN data do not match'
    elif changed == 'role':
        development = development.with_name('assessment')
        message = 'development receipt directory'
    elif changed == 'epoch':
        real = execution.read_development

        def bad_fold(*args):
            panel, receipt = real(*args)
            receipt['inner'][0]['epoch_fit'] = [21]
            return panel, receipt

        monkeypatch.setattr(execution, 'read_development', bad_fold)
        message = 'epoch-fit rows'

    def forbidden(*args, **kwargs):
        pytest.fail('A fit was started before the complete input was validated')

    monkeypatch.setattr(execution, '_fit_branch', forbidden)
    with pytest.raises(ValueError, match=message):
        execution.run_on_development(plan, key, development)
