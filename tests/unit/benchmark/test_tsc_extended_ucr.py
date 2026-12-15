from random import Random

import numpy as np
import pytest

from fedot_ind.core.optimizer.evaluation.contracts import EvaluationTask
from fedot_ind.tools.class_image_summary import select_class_rows, summarize_class_images

from benchmark.industrial.experiments.supervised_pilot.dag import SupervisedDag
from benchmark.industrial.experiments.supervised_pilot.data import Panel
from benchmark.industrial.experiments.supervised_pilot.runtime import ValidationFold
from benchmark.industrial.experiments.supervised_pilot.space import CWT_CNN, MINIROCKET_LOGREG, Branch
from benchmark.industrial.experiments.supervised_pilot.staged import (
    PilotAccelerator, PreparedHead, execute_pilot_stages, prepare_candidate,
)
from benchmark.industrial.experiments.supervised_pilot.training import TrainingHyperparameters
from benchmark.industrial.experiments.supervised_pilot.tsc_class_images import export_class_images
from benchmark.industrial.experiments.supervised_pilot.tsc_riemann import TscRiemannTransform, riemann_view
from benchmark.industrial.experiments.supervised_pilot.tsc_runtime_v3 import TscJob, evaluate_tsc
from benchmark.industrial.experiments.supervised_pilot.tsc_space_v3 import (
    ELITES, EVOLUTION_GENERATIONS, POPULATION, TscGraph, TscSpace, feature_component, parse_tsc_graph, propose,
)
from benchmark.industrial.experiments.supervised_pilot.tsc_v3_admission import trials
from fedot_ind.core.optimizer.evaluation.dask_stages import AcceleratorBudget


def _panel():
    rng = np.random.default_rng(42)
    target = np.tile(['a', 'b'], 12)
    values = rng.normal(size=(len(target), 1, 24))
    values[target == 'b', 0] += 2 * np.sin(np.arange(24))
    return Panel('Synthetic', np.arange(len(target)), values, target)


def test_default_space_includes_mixed_graphs_and_excludes_minirocket():
    space = TscSpace(1, 100)
    cases = dict(trials(space, 42))
    shared = cases['shared'].components[0]
    dag = cases['bypass'].components[0]
    assert isinstance(shared, SupervisedDag) and len(shared.nodes) == 5
    assert any(node.operation == 'feature_join' for node in dag.nodes)
    graph = TscGraph.of((dag, Branch(CWT_CNN)), 'logistic')
    assert graph.key == TscGraph.of((Branch(CWT_CNN), dag), 'logistic').key
    assert parse_tsc_graph(graph.record()).record() == graph.record()
    assert graph.requires_cuda and len(graph.to_history_graph().root_node.nodes_from) == 2
    with pytest.raises(ValueError, match='outside'):
        TscGraph.of((Branch(MINIROCKET_LOGREG),))
    with pytest.raises(ValueError, match='outside'):
        parse_tsc_graph(dict(graph.record(), components=[dict(
            operations=MINIROCKET_LOGREG, parameter=0)], fusion='mean'))


def test_admission_graphs_do_not_depend_on_the_mutation_sample():
    space = TscSpace(1, 24)
    baselines = {label: graph.key for label, graph in trials(space, 42)}
    assert {'tree', 'shared', 'bypass'} <= baselines.keys()
    assert len({baselines[label] for label in ('tree', 'shared', 'bypass')}) == 3
    assert {label: graph.key for label, graph in trials(space, 9)} == baselines


def test_space_can_propose_30_generations_without_repeating_evaluations():
    space = TscSpace(1, 24)
    current = space.initial()
    seen = {graph.key for graph in current}
    rng = Random(42)
    assert len(seen) == POPULATION
    for generation in range(1, EVOLUTION_GENERATIONS + 1):
        parents = tuple(rng.sample(current, ELITES))
        new = propose(space, parents, seen, seed=generation, count=POPULATION - ELITES)
        assert len(new) == POPULATION - ELITES
        assert not ({item.graph.key for item in new} & seen)
        assert all(item.parent is None or item.parent in {graph.key for graph in parents} for item in new)
        seen.update(item.graph.key for item in new)
        current = (*parents, *(item.graph for item in new))
    assert len(seen) == 250


def test_riemann_reuses_lagged_features_and_fits_class_centres_on_train():
    panel = _panel()
    model = TscRiemannTransform('riemann_torch_tangent_mdm', panel.features.shape[1:])
    train = model.fit_transform(panel.features[:16], panel.target[:16])
    assert riemann_view(1, 24)['params']['lags'] == (0, 1, 2, 3)
    assert riemann_view(3, 24)['builder'] == 'covariance'
    assert train.shape == (16, 12)  # 4*5/2 tangent coordinates plus two class distances.
    score = model.transform(panel.features[16:])
    assert score.shape == (8, 12)
    np.testing.assert_allclose(model.transform(panel.features[16:][::-1]), score[::-1])


def test_tsc_mixed_classical_graph_learns_fusion_only_on_nested_train():
    panel = _panel()
    fit, score = panel.take(range(16)), panel.take(range(16, 24))
    fold = ValidationFold(fit, score, (0, 1))
    graph = dict(trials(TscSpace(1, 24), 42))['riemann_torch_tangent_mdm_weighted']
    value = evaluate_tsc(EvaluationTask(graph.key, 42), TscJob(graph, (fold,), ('a', 'b'), {}, 'cpu'))
    first, = value['folds']
    assert first['keys'] == score.rows.tolist()
    assert set(first['fusion']['tuning_keys']) == set(fit.rows)
    assert all(not set(split['score_keys']) & set(split['fit_keys']) for split in first['fusion']['oof_folds'])
    assert 0 <= value['loss'] <= 1


def test_mixed_neural_graph_rejects_an_implicit_cpu_fallback():
    graph = TscGraph.of((Branch(CWT_CNN), feature_component('riemann_torch_tangent', 'logreg')))
    with pytest.raises(ValueError, match='explicit CUDA'):
        evaluate_tsc(EvaluationTask(graph.key, 42), TscJob(graph, (), ('a', 'b'), {}, 'cpu'))


def test_dask_prepares_mixed_graph_on_cpu_but_reserves_gpu_for_neural_stage(monkeypatch):
    panel = _panel()
    fold = ValidationFold(panel.take(range(16)), panel.take(range(16, 24)), (0, 1))
    graph = TscGraph.of((Branch(CWT_CNN), feature_component('riemann_torch_tangent', 'logreg')))
    recipes = {'cnn2d_classifier': TrainingHyperparameters(.001, 16)}
    payload = (EvaluationTask(graph.key, 42), TscJob(graph, (fold,), ('a', 'b'), recipes, 'cuda:0'))
    prepared = prepare_candidate(payload)
    mixed, = prepared.folds
    inputs, = mixed
    neural, = [item for item in inputs if isinstance(item, PreparedHead)]
    classical, = [item for item in inputs if not isinstance(item, PreparedHead)]
    assert neural.fit.shape[0] == 16 and neural.params['device'] == 'cuda:0'
    assert classical[0].shape == (8, 2)

    def observe(plan, jobs, evaluator, *, stages, **kwargs):
        chain, = stages.chains
        return [(stage.name, stage.accelerator_mib) for stage in chain]

    monkeypatch.setattr('benchmark.industrial.experiments.supervised_pilot.staged.execute_dask_plan', observe)
    reservation = PilotAccelerator(AcceleratorBudget(2, 16384), 8192)
    assert execute_pilot_stages(None, (payload,), session=None, accelerator=reservation) == [
        ('prepare', 0), ('neural', 8192),
    ]


def test_class_images_preserve_class_and_key_identity():
    labels = {12: 'a', 14: 'a', 25: 'b', 33: 'b'}
    keys = (14, 33, 12, 25)
    values = np.asarray([8., 20., 2., 18.]).reshape(4, 1, 1, 1)
    a, b = summarize_class_images(values, keys, labels)
    assert (a.representative_row, b.representative_row) == (12, 25)
    assert (a.median.item(), a.iqr.item(), a.representative.item()) == (5, 3, 2)
    assert select_class_rows(labels, limit=1) == select_class_rows(dict(reversed(list(labels.items()))), limit=1)
    with pytest.raises(ValueError, match='keys'):
        summarize_class_images(values, (14, 33, 12, 55), labels)


@pytest.mark.parametrize(('kind', 'planes'), [('cwt', 1), ('recurrence', 3)])
def test_class_image_export_preserves_plane_metadata_and_has_a_preview(tmp_path, kind, planes):
    output = tmp_path / kind
    metadata = export_class_images(_panel(), output, representation=kind, train_sha256='digest',
                                   limit=3, preview_planes=1)
    assert metadata['source'] == 'development_train'
    assert len(metadata['axes']['planes']) == planes
    assert [len(row['sample']) for row in metadata['classes']] == [3, 3]
    with np.load(output / 'classes.npz', allow_pickle=False) as arrays:
        assert arrays['median'].shape[:2] == (2, planes)
        assert np.all(arrays['iqr'] >= 0)
    assert (output / 'plane-00-00.png').read_bytes().startswith(b'\x89PNG')
