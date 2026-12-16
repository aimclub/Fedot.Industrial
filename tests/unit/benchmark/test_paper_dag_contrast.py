from collections import Counter
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from benchmark.industrial.experiments.supervised_pilot import paper_dag_search as search
from benchmark.industrial.experiments.supervised_pilot.dag import parse_dag, shared_comparison_graph
from benchmark.industrial.experiments.supervised_pilot.dag_mutations import add_feature_path
from benchmark.industrial.experiments.supervised_pilot.head_params import head_params
from benchmark.industrial.experiments.supervised_pilot.paper_dag_space import DagSpace, Shape, ShapeRejection, structure


@pytest.fixture
def plan():
    return search.Plan('Synthetic', DagSpace(1, 24), 42, '1' * 64, '2' * 64, '3' * 64, '4' * 64,
                       search.Budget(12, 100))


def _metric(graph):
    return search.Outcome('scored', 0., loss=len(graph.nodes) / 24)


def _trace(report):
    return [(row['family'], row['parent'], row['graph_sha256'], row['status']) for row in report['attempts']]


def test_only_the_geometry_filter_distinguishes_shared_and_bypass_from_tree(plan):
    ordinary = shared_comparison_graph(shared=False)
    shared = shared_comparison_graph(shared=True)
    bypass = add_feature_path(ordinary, 'a', bypass=True)
    independent_join = plan.space.initial()[-1]
    assert any(node.operation == 'feature_join' for node in independent_join.nodes)
    for candidate in (ordinary, independent_join):
        assert plan.space.validate(candidate, Shape.TREE) == plan.space.validate(candidate, Shape.DAG)
        assert structure(candidate) == dict(shared_nodes=0, bypasses=0)
    for candidate in (shared, bypass):
        assert plan.space.validate(candidate, Shape.DAG)['shared_nodes'] == 1
        assert parse_dag(candidate.record()).key == candidate.key
        with pytest.raises(ShapeRejection, match='no shared computation or bypass'):
            plan.space.validate(candidate, Shape.TREE)
    assert structure(bypass)['bypasses'] == 1


def test_recurrence_and_head_parameters_do_not_depend_on_the_shape(plan):
    ordinary = shared_comparison_graph(shared=False)
    shared = shared_comparison_graph(shared=True)
    for operation in ('logreg', 'pilot_rf'):
        left, right = [next(node for node in graph.nodes if node.operation == operation)
                       for graph in (ordinary, shared)]
        for index in range(4):
            left, right = replace(left, parameter=index), replace(right, parameter=index)
            assert head_params(left.operation, left.parameter, plan.seed) == head_params(
                right.operation, right.parameter, plan.seed)
    assert 'minirocket_extractor' not in plan.space.operations
    with pytest.raises(ValueError, match='outside the frozen classical TSC catalog'):
        plan.space.validate(shared_comparison_graph(regression=True), Shape.DAG)


def test_cycle_is_rejected_by_common_graph_parser():
    record = dict(version='supervised_dag@1', root='head', nodes=[
        dict(key='extractor', operation='feature_scale', parents=['extractor'], parameter=0),
        dict(key='head', operation='logreg', parents=['extractor'], parameter=0),
    ])
    with pytest.raises(ValueError, match='cycle'):
        parse_dag(record)


def test_all_search_arms_share_starts_and_both_limits(plan):
    reports = [search.run_arm(plan, plan.key, arm, _metric)
               for arm in ('tree_evolution', 'dag_evolution', 'dag_random')]
    keys = [graph.key for graph in plan.space.initial()]
    for report in reports:
        assert [row['graph_sha256'] for row in report['attempts'][:4]] == keys
        assert report['evaluation_limit'] == 12 and report['proposal_limit'] == 100
        assert report['plan_sha256'] == plan.key
        assert report['status'] == 'complete'
        assert sum(report['counts'].values()) == len(report['attempts']) <= 100
        assert report['admitted'] == report['counts']['scored'] == 12
    assert all(not row['structure']['shared_nodes'] and not row['structure']['bypasses']
               for row in reports[0]['attempts'] if row['status'] == 'scored')
    assert reports[0]['counts']['shape_rejected'] > 0
    assert reports[1]['counts']['shape_rejected'] == 0
    fixed = search.run_arm(plan, plan.key, 'fixed', _metric)
    assert fixed['counts']['scored'] == 1 and fixed['winner']['graph_sha256'] == keys[0]


def test_random_ignores_fitness_and_can_leave_the_start_pool(plan):
    result = search.run_arm(plan, plan.key, 'dag_random', _metric)
    inverted = search.run_arm(plan, plan.key, 'dag_random',
                              lambda graph: search.Outcome('scored', 0., loss=1 - _metric(graph).loss))
    assert _trace(result) == _trace(inverted)
    assert result['winner'] != inverted['winner']
    assert any(row['parent'] not in {None, *(graph.key for graph in plan.space.initial())}
               for row in result['attempts'])
    guided = search.run_arm(plan, plan.key, 'dag_evolution', _metric)
    reversed_guided = search.run_arm(plan, plan.key, 'dag_evolution',
                                     lambda graph: search.Outcome('scored', 0., loss=1 - _metric(graph).loss))
    assert _trace(guided) != _trace(reversed_guided)


def test_accounting_charges_rejections_duplicates_invalid_and_failed_evaluations(plan, monkeypatch):
    plan = replace(plan, budget=search.Budget(5, 8))
    previous = plan.space.initial()[0]
    proposed = iter((
        ('duplicate', previous, None),
        ('share', shared_comparison_graph(shared=True), None),
        ('scale', None, 'inapplicable'),
        ('scale', add_feature_path(shared_comparison_graph(shared=False), 'a', bypass=False), None),
    ))
    monkeypatch.setattr(search, 'draw', lambda *_: next(proposed))
    evaluations = Counter()

    def evaluate(graph):
        evaluations[graph.key] += 1
        if graph.key == previous.key:
            return search.Outcome('timed_out', 1., reason='synthetic limit')
        return _metric(graph)

    report = search.run_arm(plan, plan.key, 'tree_evolution', evaluate)
    assert len(evaluations) == 5 and max(evaluations.values()) == 1
    assert report['admitted'] == 5 and report['status'] == 'incomplete'
    assert report['counts'] == dict(invalid=1, shape_rejected=1, duplicate=1, scored=4, failed=0, timed_out=1)
    assert len(report['attempts']) == 8
    assert search.paired_contrasts(plan, plan.key, [report])['contrasts']['structure']['states'] == dict(
        dag_evolution='missing', tree_evolution='incomplete')


def test_paired_contrasts_use_the_correct_reference_and_reject_mismatched_budget(plan):
    scores = {'dag_evolution': .2, 'tree_evolution': .3, 'dag_random': .1}
    reports = {arm: search.run_arm(plan, plan.key, arm, lambda graph: search.Outcome('scored', 0., loss=loss))
               for arm, loss in scores.items()}
    partial = search.paired_contrasts(plan, plan.key, [reports['dag_evolution'], reports['tree_evolution']])
    assert partial['contrasts']['structure']['dag_evolution_minus_reference_loss'] == pytest.approx(-.1)
    assert partial['contrasts']['strategy']['dag_evolution_minus_reference_loss'] is None
    full = search.paired_contrasts(plan, plan.key, reports.values())
    assert full['contrasts']['strategy']['dag_evolution_minus_reference_loss'] == pytest.approx(.1)
    with pytest.raises(ValueError, match='shape, strategy or budget'):
        search.paired_contrasts(plan, plan.key, [dict(reports['tree_evolution'], evaluation_limit=23)])
    with pytest.raises(ValueError, match='recorded evaluations'):
        search.paired_contrasts(plan, plan.key, [dict(reports['tree_evolution'], winner={})])
    with pytest.raises(ValueError, match='same TRAIN plan'):
        search.paired_contrasts(replace(plan, split_sha256='5' * 64), replace(plan, split_sha256='5' * 64).key,
                                reports.values())


def test_exhausted_proposals_do_not_turn_a_short_arm_into_a_comparison(plan, monkeypatch):
    plan = replace(plan, budget=search.Budget(6, 7))
    repeated = plan.space.initial()[0]
    monkeypatch.setattr(search, 'draw', lambda *_: ('restart', repeated, None))
    report = search.run_arm(plan, plan.key, 'dag_evolution', _metric)
    assert report['admitted'] == 4 and len(report['attempts']) == 7
    assert report['counts']['duplicate'] == 3 and report['status'] == 'incomplete'
    paired = search.paired_contrasts(plan, plan.key, [report])
    assert all(row['dag_evolution_minus_reference_loss'] is None for row in paired['contrasts'].values())
    with pytest.raises(ValueError, match='coverage accounting'):
        search.paired_contrasts(plan, plan.key, [dict(report, status='complete')])


def test_bad_plan_or_evaluation_shape_is_not_an_experiment(plan):
    with pytest.raises(ValueError, match='independent pin'):
        search.run_arm(plan, '0' * 64, 'fixed', lambda _: pytest.fail('must not evaluate'))
    with pytest.raises(ValueError, match='all four starts'):
        search.Budget(3, 10)
    with pytest.raises(ValueError, match='balanced-accuracy loss'):
        search.Outcome('scored', 0., loss=2)
    with pytest.raises(ValueError, match='requires a reason'):
        search.Outcome('failed', 0.)
    with pytest.raises(TypeError, match='Outcome'):
        search.run_arm(plan, plan.key, 'fixed', lambda _: 0.)


def test_development_entry_point_locks_runtime_data_and_common_objective(plan, monkeypatch):
    from benchmark.industrial.experiments.supervised_pilot import data

    calls = []
    package = search.__package__
    fit = SimpleNamespace(target=['0', '1'])
    folds = tuple(SimpleNamespace(index=index, fit=fit, score=fit) for index in range(2))
    panel = SimpleNamespace(dataset=plan.dataset, features=SimpleNamespace(shape=(4, 1, 24)))
    receipt = dict(classes=['0', '1'], train_sha256=plan.train_sha256, split_sha256=plan.split_sha256)

    def read(directory, pin):
        assert directory == 'synthetic-only' and pin == plan.development_sha256
        calls.append('development')
        return panel, receipt

    def fake_score(graph, actual_fold, classes, seed):
        assert actual_fold in folds and classes == ('0', '1') and seed == plan.seed
        assert graph.key == plan.space.initial()[0].key
        calls.append('synthetic-score')
        return {'metrics': {'balanced_accuracy': (.75, .5)[actual_fold.index]}}

    monkeypatch.setattr(data, 'read_development', read)
    monkeypatch.setitem(sys.modules, package + '.dag_comparison', SimpleNamespace(_evaluate_arm=fake_score))
    monkeypatch.setitem(sys.modules, package + '.execution', SimpleNamespace(_folds=lambda *_: folds))
    monkeypatch.setitem(sys.modules, package + '.search_journal',
                        SimpleNamespace(runtime_revision=lambda: plan.runtime_sha256))
    result = search.run_on_development(plan, plan.key, 'fixed', 'synthetic-only')
    assert calls == ['development', 'synthetic-score', 'synthetic-score'] and result['winner']['loss'] == .375
    with pytest.raises(ValueError, match='frozen arm and runtime'):
        changed = replace(plan, runtime_sha256='5' * 64)
        search.run_on_development(changed, changed.key, 'fixed', 'synthetic-only')
    assert calls.count('development') == 1
    with pytest.raises(ValueError, match='development data do not match'):
        changed = replace(plan, split_sha256='5' * 64)
        search.run_on_development(changed, changed.key, 'fixed', 'synthetic-only')
    assert calls.count('synthetic-score') == 2
