import json
from collections import Counter
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_views_execution as fixed
from benchmark.industrial.experiments.supervised_pilot import paper_views_search as search
from benchmark.industrial.experiments.supervised_pilot import paper_views_search_execution as execution
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role, canonical_bytes, digest


CLASSES = ('a', 'b')


def _members(report):
    return tuple(row['members'] for row in report['attempts'])


def test_policies_have_the_same_starts_and_budget_but_only_adaptive_responds_to_scores():
    adaptive_pairs = set()
    rng = Random(31)
    for seed in range(32):
        landscape = {members: rng.random() for members in search.CATALOG}
        result = search.run_policies(seed, landscape.__getitem__)
        for policy in result.values():
            members = _members(policy)
            assert members[:4] == search.STARTS
            assert len(set(members)) == 7
            assert len(policy['attempts']) == 7
            assert Counter(map(len, members)) == {2: 5, 3: 2}
            assert policy['winner'] == max(members, key=landscape.__getitem__)
        for row in result['adaptive']['attempts'][4:]:
            parent, child = set(row['parent']), set(row['members'])
            assert len(parent - child) <= 1 and len(child - parent) <= 1
        assert _members(result['fixed_menu']) == search.FIXED_MENU
        flipped = search.run_policies(seed, lambda members: 1 - landscape[members])
        assert _members(flipped['fixed_menu']) == _members(result['fixed_menu'])
        adaptive_pairs.add(_members(result['adaptive']) != _members(flipped['adaptive']))
    assert True in adaptive_pairs


def test_ties_prefer_fewer_branches_and_then_canonical_order():
    for policy in search.run_policies(42, lambda members: 0.6).values():
        assert policy['winner'] == min(_members(policy), key=lambda members: (len(members), members))
    with pytest.raises(ValueError, match='finite accuracy'):
        search.run_policies(42, lambda members: np.nan)


def _prediction(rows, probabilities, *, seed=42):
    return dict(keys=tuple(map(int, rows)), classes=CLASSES, probabilities=probabilities,
                seed=seed, image_shape=(3, 10, 4), trainable_parameters=101, preparation_seconds=.2,
                training_seconds=1.5, prediction_seconds=.1)


def test_paired_score_has_signed_deltas_and_only_scores_frozen_members():
    rows = (21, 20)
    labels = np.array([0, 1])
    library = {name: _prediction(rows, [[.9, .1], [.25, .75]]) for name in search.LIBRARY}
    library['recurrence_a'] = _prediction(rows, [[.15, .85], [.85, .15]])
    library['table'] = _prediction(rows, [[.3, .7], [.8, .2]])
    winners = dict(fixed_menu=('table', 'recurrence_a'), adaptive=('raw', 'cwt_a'))
    report = search.paired_score(rows, CLASSES, labels, library, winners)
    assert report['adaptive_minus_fixed']['accuracy'] == 1
    assert report['adaptive_minus_fixed']['log_loss'] < 0
    assert report['arms']['adaptive']['serial_branch_seconds']['training_seconds'] == 3
    assert report['errors'] == dict(both_wrong=0, candidate_only_wrong=0, reference_only_wrong=2, disagreement=2)
    assert report['paired_rows'] == 2
    with pytest.raises(ValueError, match='frozen winner'):
        search.paired_score(rows, CLASSES, labels, library, {**winners, 'adaptive': ('raw',)})
    with pytest.raises(ValueError, match='complete common'):
        search.select(42, rows, CLASSES, labels, {'raw': library['raw']})
    library['cwt_a']['keys'] = rows[::-1]
    with pytest.raises(ValueError, match='rows or class order'):
        search.select(42, rows, CLASSES, labels, library)


def _development(path, *, flipped=False, bad_fit=False, overlapping=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fit, score = tuple(range(12)), (20, 21, 22, 23)
    rows = (*fit, *score)
    target = np.array([CLASSES[(key + int(flipped and key in score)) % 2] for key in rows])
    if bad_fit:
        target[1:8] = 'a'
    panel = Panel('Tiny', np.array(rows), np.ones((len(rows), 1, 8)), target)
    fold = dict(fit=fit, score=score if not overlapping else (11, *score[1:]),
                epoch_fit=fit[:8], epoch_validation=fit[8:])
    receipt = _write_role(path, panel, dict(role='development', classes=CLASSES, development=rows,
                                            train_sha256='a' * 64, split_sha256='b' * 64, inner=[fold]))
    plan = fixed.Plan('Tiny', 'a' * 64, 'b' * 64, digest(canonical_bytes(receipt)), 'd' * 64, 42, 'cpu')
    return plan, path


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    from benchmark.industrial.experiments.supervised_pilot import search_journal

    monkeypatch.setattr(search_journal, 'runtime_revision', lambda: 'd' * 64)
    return tmp_path


def test_outer_targets_do_not_change_mixtures_and_both_phases_use_four_fits(monkeypatch, synthetic):
    calls = []

    def fake_fit(name, fold, codec, *, seed, device):
        assert not hasattr(fold.score, 'target')
        assert device == 'cpu' and seed == 42
        fit_keys, score_keys = tuple(fold.fit.rows), tuple(fold.score.rows)
        assert not set(fit_keys) & set(score_keys)
        assert set(fold.epoch_validation) < set(fit_keys)
        calls.append((name, fit_keys, score_keys))
        confidence = dict(raw=.9, table=.65, recurrence_a=.55, cwt_a=.2)[name]
        result = [[confidence, 1 - confidence] if key % 2 == 0 else [1 - confidence, confidence]
                  for key in score_keys]
        return _prediction(score_keys, result)

    monkeypatch.setattr(fixed, '_fit_branch', fake_fit)
    reports = []
    for flipped in (False, True):
        source, path = _development(synthetic / str(flipped) / 'development', flipped=flipped)
        plan = execution.prepare_plan(source, path)
        if not flipped:
            assert not calls
        assert set(plan.folds[0].selection_epoch_validation) < set(range(8))
        output = execution.run_on_development(plan, plan.key, path)
        assert output['planned_branch_fits_per_phase_and_arm'] == 4
        json.dumps(output, allow_nan=False)
        reports.append(output['folds'][0])
    assert [row[0] for row in calls] == list(search.LIBRARY) * 4
    assert calls[0][1:] == (tuple(range(8)), (8, 9, 10, 11))
    assert calls[4][1:] == (tuple(range(12)), (20, 21, 22, 23))
    first, second = reports
    for name in search.POLICIES:
        assert first['selection']['policies'][name]['attempts'] == second['selection']['policies'][name]['attempts']
        assert first['arms'][name]['members'] == second['arms'][name]['members']
        assert first['arms'][name]['accuracy'] == 1.0
        assert second['arms'][name]['accuracy'] == 0.0
    frozen = dict(first['selection']['freeze'])
    assert frozen.pop('sha256') == digest(canonical_bytes(frozen))


@pytest.mark.parametrize(('phase', 'status'), [('selection', 'incomplete_selection'), ('refit', 'incomplete_refit')])
def test_failures_do_not_reallocate_budget_or_produce_partial_delta(monkeypatch, synthetic, phase, status):
    source, path = _development(synthetic / 'development')
    plan = execution.prepare_plan(source, path)

    def fake_fit(name, fold, codec, *, seed, device):
        is_selection = min(fold.score.rows) < 20
        if name == 'cwt_a' and is_selection == (phase == 'selection'):
            raise TimeoutError('synthetic timeout')
        return _prediction(fold.score.rows, [[.6, .4]] * len(fold.score.rows))

    monkeypatch.setattr(fixed, '_fit_branch', fake_fit)
    output = execution.run_on_development(plan, plan.key, path)['folds'][0]
    assert output['status'] == status
    assert output[phase]['failures']['cwt_a']['kind'] == 'TimeoutError'
    assert output['paired_rows'] == 0 and 'adaptive_minus_fixed' not in output
    assert ('policies' in output['selection']) == (phase == 'refit')


def test_overlaps_scarce_classes_changed_roles_and_wrong_roles_refuse_fit(monkeypatch, synthetic):
    def forbid(*args, **kwargs):
        pytest.fail('A fit was started on invalid data')

    monkeypatch.setattr(fixed, '_fit_branch', forbid)
    for settings, reason in (({'bad_fit': True}, 'at least two'),
                             ({'overlapping': True}, 'disjoint fit and score object keys')):
        source, path = _development(synthetic / reason / 'development', **settings)
        with pytest.raises(ValueError, match=reason):
            execution.prepare_plan(source, path)
    source, path = _development(synthetic / 'ok' / 'development')
    expected = execution.prepare_plan(source, path)
    forged = replace(expected, folds=(replace(expected.folds[0], selection_score=(20, 21)),))
    with pytest.raises(ValueError, match='independent pin'):
        execution.run_on_development(forged, expected.key, path)
    with pytest.raises(ValueError, match='sealed development'):
        execution.run_on_development(forged, forged.key, path)
    with pytest.raises(ValueError, match='development receipt directory'):
        execution.prepare_plan(source, path.with_name('assessment'))
