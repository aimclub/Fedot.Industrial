from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_finalization as final
from benchmark.industrial.experiments.supervised_pilot.data import Panel, _write_role
from benchmark.industrial.experiments.supervised_pilot.late_fusion import BranchView
from benchmark.industrial.experiments.supervised_pilot.paper_finalization_trials import (
    FoldScore, ServingModel, TrialScores, build_evaluator, frozen_branch_effects,
)
from benchmark.industrial.experiments.supervised_pilot.space import Branch, QUANTILE_LOGREG, RQA_LOGREG
from benchmark.industrial.experiments.supervised_pilot.tsc_continuation import seal_record
from benchmark.industrial.experiments.supervised_pilot.tsc_followup_trials import TrialPolicy
from benchmark.industrial.experiments.supervised_pilot.tsc_pruning import EvaluationFailure, PruningPolicy
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import VERSION, TscGraph, _component_key
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_c50 import C50Receipt
from benchmark.industrial.protocols.schema import ProtocolError


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    seed, train, split = 42, 'a' * 64, 'b' * 64
    classes = ('a', 'b')
    graph = TscGraph.of((Branch(QUANTILE_LOGREG), Branch(RQA_LOGREG)), 'weighted_mean')
    rows = np.arange(32)
    panel = Panel('Fixture', rows, np.arange(32 * 24).reshape(32, 1, 24), np.tile(classes, 16))
    dev, assess = tmp_path / 'development', tmp_path / 'assessment'
    held = (27, 24, 28, 25, 30, 26, 31, 29)
    inner = [dict(fit=list(range(offset, offset + 12)), score=list(range(12 - offset, 24 - offset)),
                  epoch_fit=list(range(offset + 4, offset + 12)), epoch_validation=list(range(offset, offset + 4)))
             for offset in (0, 12)]
    shared = dict(train_sha256=train, split_sha256=split, classes=classes)
    dev_receipt = _write_role(dev, panel.take(tuple(range(24))), dict(
        **shared, role='development', development=list(range(24)), inner=inner,
        final_epoch_fit=list(range(4, 24)), final_epoch_validation=list(range(4))))
    holdout_receipt = _write_role(assess, panel.take(held), dict(**shared, role='assessment', assessment=held))
    source = dict(dataset='Fixture', seed=seed, status='complete', official_test_used=False, graph_version=VERSION,
                  development_sha256=identity(dev_receipt), train_sha256=train, generations=30,
                  runtime_sha256='e' * 64, classes=classes, recipes={},
                  winner=dict(graph=graph.record(), graph_sha256=graph.key, loss=.3), steps=[
                      dict(index=i, carried=2 if i else 0, candidates=8 if i else 10,
                           evaluated=8 if i else 10, status='complete') for i in range(31)])
    monkeypatch.setattr(final, 'runtime_revision', lambda: 'f' * 64)
    policy = final.Policy(TrialPolicy(PruningPolicy(max_trials=6), tuning_trials=2, warmups=1, repeats=3),
                          max_pruned_nodes=4, max_removed_nodes=3, log_loss_increase=.05)
    plan = final.Plan('Fixture', seed, 'c' * 64, train, split, identity(dev_receipt), identity(holdout_receipt),
                      identity(source), 'f' * 64, 'd' * 64, 'cpu', 2, policy)
    return plan, source, dev, assess, graph, panel, held


def _scores(request, *, quality=.80, log_loss=.3, ns=100, parameters=None):
    return TrialScores(request.key, tuple(
        FoldScore(tuple(map(int, fold.score.rows)), quality, quality, log_loss,
                  C50Receipt(request.key, request.job.graph.key, p.key, (ns,)
                             * p.repetitions, ns * (p.repetitions + 1)),
                  parameters) for fold, p in zip(request.job.folds, request.profiles, strict=True)))


def _evaluator(request, *, assessment_harm=False):
    pruned = len(request.job.graph.components) == 1
    tuned = bool(request.job.recipe.overrides)
    quality = .80 + .05 * tuned
    if assessment_harm and pruned and not tuned:
        quality -= .10
    return _scores(request, quality=quality, ns=60 if pruned else 100, parameters=100 if pruned else None)


def test_paired_arms_use_disjoint_train_roles_without_reselecting_on_assessment(protocol, monkeypatch):
    plan, source, dev, assess, graph, _, held = protocol
    calls = []
    real_read = final.read_assessment

    def open_assessment(*args):
        calls.append('assessment-opened')
        return real_read(*args)

    def score(request):
        calls.append(request.phase)
        if request.phase == 'selection':
            assert all(not set(f.fit.rows).intersection(held) and not set(f.score.rows).intersection(held)
                       for f in request.job.folds)
        else:
            fold, = request.job.folds
            assert tuple(fold.fit.rows) == tuple(range(24))
            assert tuple(fold.score.rows) == held
        return _evaluator(request, assessment_harm=request.phase == 'assessment')

    monkeypatch.setattr(final, 'read_assessment', open_assessment)
    frozen = final.freeze_selection(plan, plan.key, source, dev, evaluate=score)
    assert set(calls) == {'selection'}
    chosen = deepcopy(frozen['payload']['variants'])
    a, b, c, d = (chosen[arm] for arm in final.VARIANTS)
    assert a['graph_sha256'] == c['graph_sha256'] == graph.key
    assert b['graph_sha256'] == d['graph_sha256'] != graph.key
    assert a['recipe_sha256'] != c['recipe_sha256'] and b['recipe_sha256'] != d['recipe_sha256']
    assessed = final.score_assessment(plan, plan.key, source, frozen, frozen['sha256'], dev, assess, evaluate=score)
    report = assessed['payload']
    assert calls.count('assessment-opened') == 1 and calls[-4:] == ['assessment'] * 4
    assert report['role'] == 'train_assessment' and not report['official_test_used']
    assert {row['graph_sha256'] for row in report['variants'].values()} == {a['graph_sha256'], b['graph_sha256']}
    paired = {(item['treatment'], item['control']): item for item in report['contrasts']}
    assert set(paired) == set(final.PAIRS)
    assert paired['B', 'A']['delta']['c50_ns'] == -40
    assert paired['B', 'A']['delta']['parameter_count'] is None
    assert paired['B', 'A']['observed_pruning_guard'] == 'fold_quality_drop'
    assert paired['D', 'C']['observed_pruning_guard'] == 'accepted'
    assert frozen['payload']['variants'] == chosen


def test_unapproved_or_mismatched_selection_cannot_open_assessment(protocol, monkeypatch):
    plan, source, dev, assess, _, _, _ = protocol
    frozen = final.freeze_selection(plan, plan.key, source, dev, evaluate=_evaluator)
    monkeypatch.setattr(final, 'read_assessment',
                        lambda *_: pytest.fail('must validate the decision before opening data'))
    with pytest.raises(ValueError, match='authorized digest'):
        final.score_assessment(plan, plan.key, source, frozen, '2' * 64, dev, assess, evaluate=_evaluator)
    payload = deepcopy(frozen['payload'])
    payload['variants']['D'] = payload['variants']['C']
    substituted = seal_record(payload)
    with pytest.raises(ProtocolError, match='factorial design'):
        final.score_assessment(plan, plan.key, source, substituted, substituted['sha256'], dev, assess,
                               evaluate=_evaluator)
    confirmation = replace(plan, cohort='confirmatory')
    with pytest.raises(ValueError, match='approved confirmatory cohort'):
        final.freeze_selection(confirmation, confirmation.key, source, dev, evaluate=_evaluator)


def test_existing_full_train_source_cannot_be_relabelled_as_development(protocol):
    plan, source, dev, _, _, _, _ = protocol
    historical = dict(source, development_sha256='2' * 64)
    corrected = replace(plan, search_sha256=identity(historical))
    with pytest.raises(ProtocolError, match='selected only on this development receipt'):
        final.freeze_selection(corrected, corrected.key, historical, dev,
                               evaluate=lambda _: pytest.fail('source is not eligible'))
    fallback = replace(plan, dataset='Fungi')
    with pytest.raises(ProtocolError, match='fixed UCR 1-NN'):
        final.freeze_selection(fallback, fallback.key, source, dev,
                               evaluate=lambda _: pytest.fail('fallback does not enter the comparison'))


def test_inner_and_assessment_receipts_reject_overlap(protocol, monkeypatch):
    plan, source, dev, assess, _, panel, _ = protocol
    real_read = final.read_development
    frozen = final.freeze_selection(plan, plan.key, source, dev, evaluate=_evaluator)
    overlapping = (0, 25, 26, 27, 28, 29, 30, 31)
    overlap_dir = assess.parent / 'invalid' / 'assessment'
    overlap_dir.parent.mkdir()
    receipt = _write_role(overlap_dir, panel.take(overlapping), dict(
        role='assessment', classes=('a', 'b'), assessment=overlapping,
        train_sha256=plan.train_sha256, split_sha256=plan.split_sha256))
    bad = replace(plan, assessment_sha256=identity(receipt))
    fixed = final.freeze_selection(bad, bad.key, source, dev, evaluate=_evaluator)
    with pytest.raises(ProtocolError, match='overlap development'):
        final.score_assessment(bad, bad.key, source, fixed, fixed['sha256'], dev, overlap_dir, evaluate=_evaluator)

    def read_bad(*args):
        development, metadata = real_read(*args)
        metadata['inner'][0]['fit'][0] = 15
        return development, metadata

    monkeypatch.setattr(final, 'read_development', read_bad)
    with pytest.raises(ProtocolError, match='disjoint'):
        final.freeze_selection(plan, plan.key, source, dev, evaluate=_evaluator)
    assert frozen['payload']['status'] == 'complete'


@pytest.mark.parametrize(('defect', 'reason'), [
    ('same_time', 'no_measurable_speedup'),
    ('worse_quality', 'fold_quality_drop'),
    ('higher_log_loss', 'log_loss_increased'),
    ('protected', None),
    ('too_much_pruned', None),
])
def test_pruning_is_not_selected_without_measured_benefit(protocol, defect, reason):
    plan, source, dev, assess, graph, _, _ = protocol
    changes = {'protected': {'protected_operations': tuple(sorted({QUANTILE_LOGREG[0], RQA_LOGREG[0]}))},
               'too_much_pruned': {'max_removed_nodes': 2}}
    if defect in changes:
        plan = replace(plan, policy=replace(plan.policy, **changes[defect]))

    def evaluate(request):
        is_pruned = request.job.graph.key != graph.key
        if is_pruned:
            return _scores(request, quality=.6 if defect == 'worse_quality' else .8,
                           ns=100 if defect == 'same_time' else 60, log_loss=.5 if defect == 'higher_log_loss' else .3)
        return _evaluator(request)

    result = final.freeze_selection(plan, plan.key, source, dev, evaluate=evaluate)
    a, b, c, d = (result['payload']['variants'][arm] for arm in final.VARIANTS)
    assert b['graph_sha256'] == a['graph_sha256'] and d['recipe_sha256'] == c['recipe_sha256']
    pruning = result['payload']['pruning']
    assert {row['result'] for row in pruning} == ({reason} if reason else set())
    report = final.score_assessment(plan, plan.key, source, result, result['sha256'], dev, assess, evaluate=evaluate)
    assert report['payload']['contrasts'][0]['observed_pruning_guard'] == 'unchanged_structure'


def test_missing_or_foreign_receipts_do_not_create_imputed_pairs(protocol):
    plan, source, dev, assess, graph, _, _ = protocol
    baseline_fail = final.freeze_selection(plan, plan.key, source, dev, evaluate=lambda _: EvaluationFailure('timeout'))
    with pytest.raises(ProtocolError, match='complete'):
        final.score_assessment(plan, plan.key, source, baseline_fail, baseline_fail['sha256'],
                               dev, assess, evaluate=_evaluator)
    with pytest.raises(ProtocolError, match='identity or fold coverage'):
        final.freeze_selection(plan, plan.key, source, dev, evaluate=lambda req: replace(_scores(req), folds=()))
    frozen = final.freeze_selection(plan, plan.key, source, dev, evaluate=_evaluator)
    report = final.score_assessment(
        plan, plan.key, source, frozen, frozen['sha256'], dev, assess,
        evaluate=lambda req: EvaluationFailure('timeout') if req.job.graph.key == graph.key else _evaluator(req))
    assert report['payload']['variants']['A']['status'] == 'unavailable'
    assert report['payload']['contrasts'][0]['status'] == 'unavailable'


def test_fixed_combiner_intervention_does_not_refit_and_verifies_control(protocol):
    _, _, _, _, graph, panel, held = protocol
    fit, score = panel.take(tuple(range(24))), panel.take(held)
    classes = ('a', 'b')
    keys = tuple(map(_component_key, graph.components))
    values = np.column_stack((score.target == 'a', score.target == 'b'))
    strong, weak = np.where(values, .9, .1), np.where(values, .55, .45)
    views = tuple(BranchView(key, classes, tuple(fit.rows), held, probs)
                  for key, probs in zip(keys, (strong, weak), strict=True))
    states = []

    def fitted_combiner(inputs):
        states.append(inputs.copy())
        return .75 * inputs[:, 0] + .25 * inputs[:, 1]

    control = .75 * strong + .25 * weak
    result = frozen_branch_effects(graph, fit, score, classes, views, control, fitted_combiner)
    assert tuple(row['branch_sha256'] for row in result) == keys and len(states) == 3
    np.testing.assert_array_equal(states[1][:, 0], np.full_like(strong, .5))
    np.testing.assert_array_equal(states[1][:, 1], weak)
    np.testing.assert_array_equal(states[2][:, 0], strong)
    assert result[0]['delta']['log_loss'] > result[1]['delta']['log_loss'] > 0.
    with pytest.raises(ProtocolError, match='archived control'):
        frozen_branch_effects(graph, fit, score, classes, views, weak, fitted_combiner)


@pytest.mark.parametrize('mismatch', [False, True])
def test_common_evaluator_checks_prediction_parity_before_c50(protocol, mismatch):
    plan, source, dev, _, _, _, _ = protocol
    called = []

    def scorer(task, job):
        assert task.candidate_id == job.recipe.key
        p = [.6, .4] if mismatch else [.5, .5]
        return dict(folds=[dict(keys=fold.score.rows.tolist(), accuracy=.8, balanced_accuracy=.8, log_loss=.5,
                                probabilities=[p] * len(fold.score.rows))
                           for fold in job.folds])

    def fit(serving):
        called.append(('fit', tuple(serving.train.rows)))

        def predict(raw):
            called.append(('predict', tuple(raw[:, 0, 0])))
            return np.full((len(raw), 2), .5)

        return ServingModel(predict, 20)

    def timing(profile, raw, predict, *, history_sha256, graph_sha256):
        assert not mismatch
        assert len(raw) == profile.batch_size
        predict(raw)
        return C50Receipt(history_sha256, graph_sha256, profile.key, (10,) * profile.repetitions, 40)

    evaluate = build_evaluator(fit, scorer=scorer, timing=timing)
    frozen = final.freeze_selection(plan, plan.key, source, dev, evaluate=evaluate)
    assert called[:2] == [('fit', tuple(range(12))), ('predict', (288, 312))]
    if mismatch:
        assert frozen['payload']['status'] == 'incomplete'
        assert frozen['payload']['reason'] == 'serving_prediction_mismatch'
        assert len(called) == 2
    else:
        assert frozen['payload']['status'] == 'complete'
        assert called[2:6] == [('predict', (288, 312)), ('fit', tuple(range(12, 24))),
                               ('predict', (0, 24)), ('predict', (0, 24))]
