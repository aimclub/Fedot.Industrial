from dataclasses import asdict, replace
from importlib.metadata import version
import json
from random import Random

import numpy as np
import pytest

from benchmark.industrial.experiments.supervised_pilot import assessment, execution
from benchmark.industrial.experiments.supervised_pilot.__main__ import main
from benchmark.industrial.experiments.supervised_pilot.data import Panel, canonical_bytes, digest, seal_tsc, tsc_splits
from benchmark.industrial.experiments.supervised_pilot.protocol import (
    TSC_SEARCH_SPACE_VERSION, TSC_VERSION, TSER_SEARCH_SPACE_VERSION, TSER_VERSION, tsc_protocol,
)
from benchmark.industrial.experiments.supervised_pilot.runtime import Job, ValidationFold, evaluate
from benchmark.industrial.experiments.supervised_pilot.space import (
    MINIROCKET_LOGREG, MINIROCKET_RIDGE, Branch, Graph, initial, parse_graph, proposals, rank,
)
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters
from benchmark.industrial.protocols.assets import LocalAsset
from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask, ExecutionResult, ExecutionStatus


@pytest.mark.parametrize('regression', [False, True], ids=['TSC', 'TSER'])
@pytest.mark.parametrize('seed', [42, 123])
def test_population_remains_unique_and_excludes_minirocket(seed, regression):
    population = initial(regression=regression)
    assert len(population) == len({graph.key for graph in population}) == 10
    assert sum(len(graph.branches) == 2 for graph in population) == 1
    scored = [(graph, i % 4) for i, graph in enumerate(population)]
    assert rank(scored) == rank(reversed(scored))
    seen = {graph.key for graph in population}
    rng = Random(seed)
    for generation in range(1, 9):
        new = proposals(population, seen, 8, tune=generation in {4, 8}, rng=rng, regression=regression)
        keys = {graph.key for graph in new}
        assert len(keys) == 8 and not keys & seen
        if generation in {4, 8}:
            assert all(any(branch.parameter for branch in graph.branches) for graph in new)
        seen.update(keys)
        population += new
    assert all('minirocket_extractor' not in branch.operations for graph in population for branch in graph.branches)
    assert all(graph.regression == regression for graph in population)


@pytest.mark.parametrize(('operations', 'regression'), [(MINIROCKET_LOGREG, False), (MINIROCKET_RIDGE, True)])
def test_minirocket_control_cannot_become_a_search_graph(operations, regression):
    baseline = Branch(operations)
    assert baseline.regression == regression
    for branches in ((baseline,), (*initial(regression=regression)[0].branches, baseline)):
        with pytest.raises(ValueError, match='standalone assessment'):
            Graph.of(branches)
    with pytest.raises(ValueError, match='standalone assessment'):
        parse_graph({'branches': [asdict(baseline)]})
    with pytest.raises(ValueError, match='baseline parameters are fixed'):
        replace(baseline, parameter=1)


def _model_id(model):
    branches = (model,) if isinstance(model, Branch) else model.branches
    return '+'.join('/'.join(branch.operations) for branch in branches)


@pytest.mark.parametrize('model', (*initial(), Branch(MINIROCKET_LOGREG)), ids=_model_id)
def test_initial_graphs_and_minirocket_control_score_in_fedot(model, monkeypatch):
    import torch
    from benchmark.industrial.experiments.supervised_pilot import training

    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    profile = replace(training.training_policy(), min_epochs=1, max_epochs=1, width=4, depth=1)
    monkeypatch.setattr(training, 'training_policy', lambda: profile)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(20, 1, 96))
    y = np.array(['a', 'b'] * 10)
    panel = Panel('Synthetic', np.arange(len(y)), x, y)
    fold = ValidationFold(panel.take(tuple(range(16))), panel.take((16, 17, 18, 19)), (12, 13, 14, 15))
    job = Job(model, (fold,), ('a', 'b'), {}, 'cpu')
    recipes = {branch.head: TrainingHyperparameters(0.001, 8) for branch in job.branches}
    try:
        result = evaluate(EvaluationTask('synthetic', 42), replace(job, recipes=recipes))
    finally:
        torch.set_num_threads(prior)
    assert 0 <= result['loss'] <= 1
    assert result['folds'][0]['keys'] == [16, 17, 18, 19]


@pytest.mark.parametrize(('regression', 'search_space'), [
    (False, TSC_SEARCH_SPACE_VERSION), (True, TSER_SEARCH_SPACE_VERSION),
])
def test_search_writes_native_history_and_never_submits_assessment(tmp_path, monkeypatch, regression, search_space):
    from golem.core.optimisers.opt_history_objects.opt_history import OptHistory

    target = np.arange(6, dtype=float) if regression else np.array(['a', 'b'] * 3)
    panel = Panel('Synthetic', np.arange(6), np.ones((6, 1, 8)), target)
    classes = () if regression else ('a', 'b')
    monkeypatch.setattr(execution, 'read_development', lambda *_: (
        panel, dict(classes=classes, inner=[dict(fit=[0, 1, 2, 3], score=[4, 5], epoch_validation=[2, 3])]),
    ))

    def fake_batch(_session, jobs, budget, seed, deadline, evaluator, attempts):
        assert len(jobs) in (8, 10)
        for _, job in jobs:
            assert isinstance(job.graph, Graph)
            assert job.graph.regression == regression
            assert all('minirocket_extractor' not in branch.operations for branch in job.branches)
            assert len(job.folds) == 1
            assert tuple(job.folds[0].score.rows) == (4, 5)
        return tuple(ExecutionResult(key, ExecutionStatus.SUCCEEDED, 0, {'loss': int(key[:6], 16) / 16**6})
                     for key, _ in jobs)

    monkeypatch.setattr(execution, '_batch', fake_batch)
    result = execution.search(None, 'unused', tmp_path, tsc_protocol().search, 42, 'development',
                              dict(development_sha256='development', recipes={}), regression=regression)
    assert result['status'] == 'complete'
    assert result['search_space'] == search_space
    assert len(result['generations']) == 9
    assert sum(row['evaluated'] for row in result['generations']) == 74
    assert len(OptHistory.load(str(tmp_path / 'opt_history.json')).generations) == 9


@pytest.mark.parametrize(('protocol', 'search_space'), [
    (TSC_VERSION, TSC_SEARCH_SPACE_VERSION), (TSER_VERSION, TSER_SEARCH_SPACE_VERSION),
])
def test_plan_identifies_the_search_space_without_changing_the_data_protocol(capsys, protocol, search_space):
    assert main(['plan', '--protocol', protocol]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['protocol'] == protocol
    assert plan['search_space'] == search_space
    assert plan['official_test_used'] is False
    assert (len(plan['tasks']) if protocol == TSC_VERSION else plan['prospective_searches']) == 8


def test_assessment_scores_minirocket_and_winner_on_the_same_held_out_rows(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from fedot_ind.core.optimizer.evaluation import dask_executor

    base = tsc_protocol()
    profile = replace(base.profile, sklearn=version('scikit-learn'))
    labels = np.array(['a', 'b'] * 20)
    raw = ''.join(f'{label}\t{i}\t{-i}\n' for i, label in enumerate(labels)).encode()
    asset = LocalAsset('ECG200_TRAIN.tsv', digest(raw))
    splits = tsc_splits(labels, profile)
    source = replace(base.datasets[0], asset=asset, shape=(40, 1, 2), development_size=32,
                     split_sha256=splits.identity)
    (tmp_path / asset.path).write_bytes(raw)
    bundle = tmp_path / 'sealed'
    seal = seal_tsc(replace(base, datasets=(source,), profile=profile), tmp_path, bundle)
    record, = seal['datasets']
    recipes = dict(development_sha256=record['development'], recipes={})
    winner = initial()[0]
    execution.write_record(tmp_path / 'search.json', dict(
        search_space=TSC_SEARCH_SPACE_VERSION, status='complete', seed=123, development_sha256=record['development'],
        recipes_sha256=digest(canonical_bytes(recipes)), winner=dict(graph=asdict(winner), graph_sha256=winner.key),
    ))

    def fake_batch(_session, jobs, _budget, seed, _deadline, evaluator, _attempts):
        models = dict(jobs)
        assert set(models) == {'winner', 'minirocket_logreg', 'quantile_logreg', 'rqa_logreg',
                               'cnn2d', 'inception', 'resnet'}
        control, chosen = models['minirocket_logreg'], models['winner']
        assert seed == 123
        assert evaluator is evaluate
        assert chosen.graph == winner
        assert control.graph == Branch(('minirocket_extractor', 'logreg'))
        assert control.folds is chosen.folds and control.classes == chosen.classes
        assert tuple(control.folds[0].fit.rows) == splits.development
        assert tuple(control.folds[0].score.rows) == splits.assessment
        return tuple(ExecutionResult(key, ExecutionStatus.SUCCEEDED, 0) for key, _ in jobs)

    monkeypatch.setattr(dask_executor, 'DaskEvaluationSession', lambda *_: nullcontext())
    monkeypatch.setattr(assessment, '_batch', fake_batch)
    assert assessment.assess(bundle / source.name, tmp_path, record, recipes, base.search) == 0
    report = execution.read_record(tmp_path / 'assessment.json')
    assert report['search_space'] == TSC_SEARCH_SPACE_VERSION
    assert report['official_test_used'] is False
    assert [row['candidate_id'] for row in report['results']].count('minirocket_logreg') == 1


@pytest.mark.parametrize(('regression', 'task'), [(False, 'TSC'), (True, 'TSER')])
def test_assessment_rejects_a_legacy_search_receipt_even_with_a_minirocket_free_winner(
    tmp_path, monkeypatch, regression, task,
):
    def forbidden(*_args):
        pytest.fail('An older search must not open development or assessment data')

    monkeypatch.setattr(assessment, 'read_development', forbidden)
    monkeypatch.setattr(assessment, '_snapshot', forbidden)
    winner = initial(regression=regression)[0]
    execution.write_record(tmp_path / 'search.json', dict(
        status='complete', development_sha256='same', recipes_sha256=digest(canonical_bytes({})),
        winner=dict(graph=asdict(winner), graph_sha256=winner.key),
    ))
    with pytest.raises(ValueError, match=f'current {task} search space'):
        assessment.assess(tmp_path, tmp_path, {'development': 'same'}, {}, tsc_protocol().search)


def test_worker_receives_the_job_and_seed_in_one_payload(monkeypatch):
    from time import time
    from types import SimpleNamespace
    from fedot_ind.core.optimizer.evaluation import dask_executor
    from fedot_ind.core.optimizer.evaluation.executors import _invoke

    def call_as_worker(plan, payloads, evaluator, **kwargs):
        return [_invoke(task, payload, evaluator) for task, payload in zip(plan.tasks, payloads, strict=True)]

    monkeypatch.setattr(dask_executor, 'execute_dask_plan', call_as_worker)
    result, = execution._batch(SimpleNamespace(max_workers=1), (('graph', 9),), tsc_protocol().search, 42,
                               time() + 10, lambda task, payload: task.seed + payload, [])
    assert result.status is ExecutionStatus.SUCCEEDED and result.value == 51


def test_pilot_transforms_do_not_reuse_shape_only_features_or_fit_on_prediction(monkeypatch):
    import torch
    from fedot import create_data
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.extensions import extension_scope
    from fedot_ind.integration.fedot.extensions import industrial_extension_scope
    from benchmark.industrial.experiments.supervised_pilot.runtime import _manifest
    from fedot_ind.core.operation.caching import DataCacher

    def forbidden(*_args, **_kwargs):
        pytest.fail('Shape-only cache must not be opened')

    monkeypatch.setattr(DataCacher, 'load_data_from_cache', forbidden)
    monkeypatch.setattr(DataCacher, 'cache_data', forbidden)
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 1, 32))
    changed = x.copy()
    changed[1:] *= 15
    train = create_data(x, target=np.arange(len(x)) % 2, task='classification', data_type='ts', use_cache=False)
    score = replace(train, features=torch.as_tensor(changed, dtype=train.features.dtype), target=None, state='predict')
    try:
        with industrial_extension_scope(), extension_scope(_manifest()):
            for name, params in (('quantile_extractor_torch', {'use_cache': False}), ('pilot_minirocket', {'seed': 42})):
                pipeline = PipelineBuilder().add_node(name, params=params).build()
                try:
                    pipeline.fit(train)
                    before = pipeline.predict(replace(train, target=None, state='predict')).features.numpy()
                    after = pipeline.predict(score).features.numpy()
                    np.testing.assert_array_equal(before[0], after[0])
                    assert not np.array_equal(before[1:], after[1:])
                finally:
                    pipeline.unfit()
    finally:
        torch.set_num_threads(prior)
