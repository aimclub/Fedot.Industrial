import json
from dataclasses import replace
from math import log

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_pareto_tsc as native
from benchmark.industrial.experiments.supervised_pilot import paper_pareto_search as search
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.paper_pareto_search import (
    ARMS, Budget, Outcome, PacketRequest, Plan, compare, read_run, run_arm, run_matched,
)
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import TscSpace
from benchmark.industrial.protocols.paper import identity
from benchmark.industrial.protocols.paper_c50 import C50Profile, C50Receipt, raw_batch_key
from benchmark.industrial.protocols.paper_pareto import Limits, Point, Quality, feasible_front, nsga2_survivors, violation
from benchmark.industrial.protocols.schema import ProtocolError
from fedot_ind.core.optimizer.evaluation import ExecutionStatus


def _point(key, loss, c50, log_loss=.3):
    return Point(key * 64, Quality(loss, log_loss), c50)


def test_log_loss_constraint_uses_uniform_train_reference_and_equal_fold_weights():
    limits = Limits(10, .45, .05, 2, log_loss_tolerance=.02)
    assert limits.max_log_loss == pytest.approx(log(2) + .02)
    assert limits.hypervolume_reference == (1., 10)
    assert violation(_point('a', .5, 10, limits.max_log_loss), limits) == 0.
    assert violation(_point('b', .02, 1, limits.max_log_loss + .00001), limits) > 0.
    folds = ({'accuracy': .5, 'balanced_accuracy': .75, 'log_loss': .4},
             {'accuracy': 1., 'balanced_accuracy': .5, 'log_loss': .8})
    assert Quality.from_folds(folds, 'accuracy').loss == .25
    result = Quality.from_folds(folds, 'balanced_accuracy')
    assert result.loss == .375 and result.log_loss == pytest.approx(.6)
    with pytest.raises(ProtocolError, match='log loss'):
        Quality.from_folds(({'accuracy': .7, 'log_loss': float('nan')},), 'accuracy')


def test_crowding_truncates_parent_offspring_front_and_exact_ties_are_stable():
    limits = Limits(10, .6, 0., 2)
    front = [_point('a', .5, 1), _point('b', .4, 2), _point('c', .2, 4), _point('d', .1, 8)]
    dominated = _point('e', .55, 9)
    infeasible = _point('f', .001, 1, 2.)
    assert set(nsga2_survivors([dominated, *front, infeasible], limits, 3)) == {front[0], front[2], front[3]}
    assert nsga2_survivors([dominated, *front, infeasible], limits, 5)[-1] == dominated
    twins = (_point('b', .2, 5), _point('a', .2, 5))
    assert nsga2_survivors(twins, limits, 1) == nsga2_survivors(reversed(twins), limits, 1) == (twins[1],)
    with pytest.raises(ProtocolError, match='unique graph'):
        nsga2_survivors((*twins, twins[0]), limits, 2)


def test_infeasible_generations_can_breed_without_claiming_feasible_winners():
    limits = Limits(10, .5, 0., 2)
    near, far = _point('a', .4, 11), _point('b', .1, 2, 2.)
    assert nsga2_survivors((far, near), limits, 1) == (near,)
    report = feasible_front((far, near), limits)
    assert report.feasible == 0 and report.measured == 2 and report.hypervolume == 0.
    assert report.least_loss is None and report.fastest is None


def test_hypervolume_uses_frozen_reference_and_excludes_infeasible_points():
    limits = Limits(10, .5, 0., 2)
    fast, quality = _point('a', .4, 2), _point('b', .2, 8)
    report = feasible_front((fast, quality, _point('c', .48, 9), _point('d', .01, 1, 1.)), limits)
    assert report.front == (fast, quality)
    assert report.least_loss == quality and report.fastest == fast
    assert report.feasible == 3 and report.hypervolume == pytest.approx(.52)
    boundary = _point('d', .4, 10, limits.max_log_loss)
    assert feasible_front((boundary,), limits).hypervolume == 0.
    assert feasible_front((boundary,), limits).feasible == 1


def _plan(mode='evaluations', limit=8):
    profile = C50Profile('cpu', 'a' * 64, 'b' * 64, 2, 1, 2)
    return Plan('Synthetic', TscSpace(1, 24), 42, 'c' * 64, 'd' * 64, 'e' * 64, 'f' * 64, '0' * 64,
                profile, Limits(10, .6, 0., 2), Budget(mode, limit), population=4, parents=2)


def _scorer(plan, now, durations):
    init = plan.space.initial()[:plan.population]
    metrics = dict(zip((g.key for g in init), ((.05, 20, .2), (.32, 2, .2), (.24, 4, .9), (.35, 1, .2))))

    def evaluate(request):
        now[0] += next(durations)
        outcomes = []
        for graph in request.graphs:
            loss, c50, log_loss = metrics.get(graph.key, (.20, 6, .2))
            receipt = C50Receipt(request.key, graph.key, plan.profile.key, (c50, c50), c50 * 3)
            outcomes.append(Outcome(graph.key, ExecutionStatus.SUCCEEDED, Quality(loss, log_loss), receipt))
        return tuple(outcomes)

    return evaluate


def _run(plan, arm, durations):
    now = [0]
    return run_arm(plan, plan.key, arm, _scorer(plan, now, iter(durations)), clock=lambda: now[0])


def test_matched_search_changes_parents_before_next_generation_and_reuses_full_scalar_archive():
    plan = _plan()
    initial = plan.space.initial()[:plan.population]
    now = [0]
    runs, report = run_matched(plan, plan.key, _scorer(plan, now, iter((4, 5, 6) * 3)), clock=lambda: now[0])
    scalar, random, nsga = runs
    assert all(run.admitted == 8 and run.packets[0].request.graphs == initial for run in (scalar, random, nsga))
    assert set(nsga.packets[0].survivors) == {initial[1].key, initial[3].key}
    assert set(scalar.packets[0].survivors) == {initial[0].key, initial[2].key}
    for run in (scalar, random, nsga):
        for before, after in zip(run.packets, run.packets[1:]):
            used = {item.parent for item in after.proposals if item.parent is not None}
            assert used and used <= set(before.survivors)
    assert nsga.packets[1].request.graphs != scalar.packets[1].request.graphs
    assert compare(plan, plan.key, (nsga, random, scalar)) == report
    assert report.comparable_budget and report.scalar.front.measured == 8
    assert report.scalar_winner.graph_sha256 == initial[0].key
    assert report.scalar.front.fastest.graph_sha256 == initial[3].key
    assert report.delta_loss_at_cap == 0. and report.ratio_c50_within_tolerance == 1.


def test_time_budget_charges_late_packet_but_it_never_updates_survivors():
    plan = _plan('elapsed_ns', 30)
    runs = tuple(_run(plan, arm, (10, 25)) for arm in ARMS)
    for run in runs:
        first, late = run.packets
        assert first.request.remaining_ns == 30 and late.request.remaining_ns == 20
        assert first.accepted and not late.accepted and late.survivors == first.survivors
        assert run.admitted == 6 and run.stop == 'budget' and run.wall_ns == 35
    report = compare(plan, plan.key, runs)
    assert report.comparable_budget and report.nsga2.front.measured == 4 and report.nsga2.late == 2
    with pytest.raises(ProtocolError, match='frozen budget'):
        compare(plan, plan.key, (*runs[:2], replace(runs[-1], plan_sha256='1' * 64)))


def test_random_dag_trajectory_is_independent_of_the_objective_values():
    plan = _plan()
    now = [0]
    score = _scorer(plan, now, iter((1, 1, 1)))

    def permute_objectives(request):
        rows = score(request)
        quality = (row.quality for row in reversed(rows))
        return tuple(replace(row, quality=q) for row, q in zip(rows, quality, strict=True))

    original = _run(plan, 'random_dag', (1, 1, 1))
    changed = run_arm(plan, plan.key, 'random_dag', permute_objectives, clock=lambda: now[0])
    assert original.packets[0].outcomes != changed.packets[0].outcomes
    for left, right in zip(original.packets, changed.packets, strict=True):
        assert left.proposals == right.proposals and left.survivors == right.survivors


def test_proposal_time_counts_towards_deadline_without_admitting_a_late_packet(monkeypatch):
    plan = _plan('elapsed_ns', 10)
    now = [0]
    original = search.propose

    def delayed(*args, **kwargs):
        now[0] += 7
        return original(*args, **kwargs)

    monkeypatch.setattr(search, 'propose', delayed)
    run = run_arm(plan, plan.key, 'nsga2', _scorer(plan, now, iter((4,))), clock=lambda: now[0])
    assert run.stop == 'budget' and run.wall_ns == 11 and run.admitted == plan.population
    assert len(run.packets) == 1 and run.packets[0].accepted


def test_count_budget_charges_failures_and_does_not_claim_a_matched_contrast_after_early_exit():
    plan = _plan()

    def fail(request):
        return tuple(Outcome(g.key, ExecutionStatus.FAILED, reason='fake failure') for g in request.graphs)

    failed = run_arm(plan, plan.key, 'nsga2', fail, clock=lambda: 0)
    report = compare(plan, plan.key, (failed, _run(plan, 'scalar', (1, 1, 1)), _run(plan, 'random_dag', (1, 1, 1))))
    assert failed.stop == 'no_measured_parents' and failed.admitted == 4
    assert report.nsga2.failed_in_budget == 4 and not report.comparable_budget
    assert report.delta_loss_at_cap is None and report.ratio_c50_within_tolerance is None


def test_packet_receipts_and_saved_parent_transitions_cannot_be_substituted():
    plan = _plan()
    now = [0]
    evaluate = _scorer(plan, now, iter((1,)))

    def different_packet(request):
        return tuple(replace(row, latency=replace(row.latency, history_sha256='2' * 64))
                     for row in evaluate(request))

    with pytest.raises(ProtocolError, match='graph, packet and profile'):
        run_arm(plan, plan.key, 'nsga2', different_packet, clock=lambda: now[0])
    run = _run(plan, 'nsga2', (1, 1, 1))
    record = json.loads(json.dumps(run.to_record()))
    replayed = read_run(plan, plan.key, record, identity(record))
    assert identity(replayed.to_record()) == identity(record)
    controls = (_run(plan, 'scalar', (1, 1, 1)), _run(plan, 'random_dag', (1, 1, 1)))
    assert compare(plan, plan.key, (run, *controls)) == compare(plan, plan.key, (replayed, *controls))
    record['packets'][0]['survivors'] = [run.packets[0].request.graphs[0].key]
    with pytest.raises(ProtocolError, match='selection policy'):
        read_run(plan, plan.key, record, identity(record))


def test_native_adapter_binds_quality_and_already_fitted_c50_on_sealed_train(monkeypatch, tmp_path):
    panel = Panel('Synthetic', np.arange(16), np.arange(16 * 24).reshape(16, 1, 24), np.tile(['a', 'b'], 8))
    fold = ValidationFold(panel.take(tuple(range(8))), panel.take(tuple(range(8, 16))), (4, 5, 6, 7), (0, 1, 2, 3))
    meta = dict(train_sha256='c' * 64, split_sha256='e' * 64, classes=['a', 'b'])
    monkeypatch.setattr(native, 'runtime_revision', lambda: 'a' * 64)
    monkeypatch.setattr(native, 'read_development', lambda path, pin: (panel, meta))
    monkeypatch.setattr(native, '_folds', lambda *args: (fold,))

    def quality(task, job):
        assert task.candidate_id == job.graph.key and job.folds == (fold,)
        return {'folds': ({'accuracy': .75, 'balanced_accuracy': .50, 'log_loss': .2},)}

    calls = []

    def fit(serving):
        calls.append('fit')
        np.testing.assert_array_equal(serving.train.features, panel.features[:8])

        def predict(raw):
            calls.append('predict')
            np.testing.assert_array_equal(raw, panel.features[8:10])
            return np.full((2, 2), .5)

        return predict

    monkeypatch.setattr(native, 'evaluate_tsc', quality)
    original = _plan()
    profile = replace(original.profile, batch_sha256=raw_batch_key(panel.features[8:10]))
    plan = replace(original, profile=profile, evaluator_sha256=native.evaluator_key('a' * 64, {}, '3' * 64))
    evaluator = native.prepare_evaluator(plan, plan.key, tmp_path, {}, fit_for_c50=fit,
                                         fit_provider_sha256='3' * 64, clock=iter(range(100)).__next__)
    request = PacketRequest(plan.key, 'nsga2', 0, (plan.space.initial()[0],), None)
    result, = evaluator(request)
    assert result.point.loss == .25 and result.point.c50_ns == 1.
    assert result.latency.history_sha256 == request.key and calls == ['fit', 'predict', 'predict', 'predict']
    with pytest.raises(ProtocolError, match='another Pareto plan'):
        evaluator(replace(request, plan_sha256='b' * 64))
