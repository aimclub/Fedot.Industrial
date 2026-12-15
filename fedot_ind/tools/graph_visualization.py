"""Render an existing FEDOT or GOLEM graph without fitting a model."""

from io import BytesIO
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from golem.core.dag.graph import Graph


def render_fedot_graph(graph: 'Graph', *, dpi: int = 110) -> bytes:
    """Return a PNG using the graph visualizer behind FEDOT's `show` method."""
    from golem.visualisation.graph_viz import GraphVisualizer
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not graph.nodes:
        raise ValueError('Cannot render an empty FEDOT graph')
    if type(dpi) is not int or dpi <= 0:
        raise ValueError('dpi must be a positive integer')
    figure = Figure(figsize=(7.5, 5), dpi=dpi, layout='tight')
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    GraphVisualizer(graph).draw_nx_dag(ax=axis, node_names_placement='nodes',
                                       font_size_scale=0.62, node_size_scale=0.75)
    axis.margins(0.26)
    axis.set_axis_off()
    with BytesIO() as output:
        canvas.print_png(output)
        return output.getvalue()
