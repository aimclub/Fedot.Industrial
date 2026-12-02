from io import BytesIO

from golem.core.dag.convert import graph_structure_as_nx_graph
from golem.core.optimisers.graph import OptGraph, OptNode
from matplotlib import pyplot as plt
from PIL import Image
import pytest

from fedot_ind.tools.graph_visualization import render_fedot_graph


def _bypass_graph():
    features = OptNode('recurrence_rqa', nodes_from=[OptNode('input')])
    scaled = OptNode('feature_scale', nodes_from=[features])
    join = OptNode('feature_join', nodes_from=[features, scaled])
    ridge = OptNode('pilot_ridge', nodes_from=[features])
    forest = OptNode('pilot_regression_forest', nodes_from=[join])
    return OptGraph(OptNode('pilot_prediction_mean', nodes_from=[ridge, forest]))


def test_native_visualizer_receives_all_edges_and_outputs_a_png(monkeypatch):
    from golem.visualisation.graph_viz import GraphVisualizer

    graph = _bypass_graph()
    _, original_nodes = graph_structure_as_nx_graph(graph)
    original_draw = GraphVisualizer.draw_nx_dag
    expected_edges = {
        ('input', 'recurrence_rqa'), ('recurrence_rqa', 'feature_scale'), ('recurrence_rqa', 'feature_join'),
        ('feature_scale', 'feature_join'), ('recurrence_rqa', 'pilot_ridge'),
        ('feature_join', 'pilot_regression_forest'), ('pilot_ridge', 'pilot_prediction_mean'),
        ('pilot_regression_forest', 'pilot_prediction_mean'),
    }

    def observe(visualizer, *args, **kwargs):
        labels = visualizer.nodes_dict
        assert visualizer.graph is graph
        assert {(str(labels[u]), str(labels[v])) for u, v in visualizer.nx_graph.edges} == expected_edges
        return original_draw(visualizer, *args, **kwargs)

    monkeypatch.setattr(GraphVisualizer, 'draw_nx_dag', observe)
    existing = plt.figure()
    try:
        before = plt.get_fignums()
        with Image.open(BytesIO(render_fedot_graph(graph, dpi=80))) as image:
            assert image.format == 'PNG'
            assert image.size == (600, 400)
            assert image.convert('L').getextrema()[0] < 128
        assert plt.get_fignums() == before
        assert list(original_nodes.values()) == graph.nodes
    finally:
        plt.close(existing)


def test_render_rejects_an_empty_graph():
    with pytest.raises(ValueError, match='empty FEDOT graph'):
        render_fedot_graph(OptGraph())


def test_render_accepts_an_unfitted_fedot_pipeline():
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder

    pipeline = PipelineBuilder().add_node('scaling').add_node('ridge').build()
    with Image.open(BytesIO(render_fedot_graph(pipeline))) as image:
        assert image.format == 'PNG'
        assert image.convert('L').getextrema()[0] < 128
