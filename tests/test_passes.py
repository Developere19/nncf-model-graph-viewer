import pytest

from model_graph_viewer.graph import Edge, Graph, Node
from model_graph_viewer.passes import apply_passes


class AppendName:
    def __init__(self, suffix):
        self.suffix = suffix

    def apply(self, graph):
        graph.nodes[0].name += self.suffix


def test_pipeline_runs_passes_in_iterable_order():
    graph = Graph([Node(0, "Parameter", name="input")], [])
    passes = (AppendName(suffix) for suffix in ("-first", "-second"))

    assert apply_passes(graph, passes) is graph
    assert graph.nodes[0].name == "input-first-second"


def test_empty_pipeline_preserves_graph():
    graph = Graph([Node(0, "Parameter")], [])

    assert apply_passes(graph) is graph
    assert graph.edges == []


def test_pipeline_identifies_invalid_pass_results():
    class RemoveSource:
        def apply(self, graph):
            del graph.nodes[0]

    graph = Graph([Node(0, "Input"), Node(1, "Output")], [Edge(0, 0, 1, 0)])

    with pytest.raises(ValueError, match="missing node 0"):
        apply_passes(graph, [RemoveSource()])
