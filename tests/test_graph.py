import pytest

from model_graph_viewer.graph import Edge, Graph, Node


def test_parallel_edges_preserve_ports_and_duplicate_names():
    source = Node(0, "Split", name="duplicate", output_count=2)
    target = Node(1, "Add", name="duplicate", input_count=2)
    edges = [Edge(0, 1, 1, 0, (1, 4)), Edge(0, 0, 1, 1)]
    graph = Graph([source, target], edges)

    assert graph.nodes == {0: source, 1: target}
    assert graph.edges == edges
    assert graph.edges[0].shape == (1, 4)
    assert graph.edges[1].shape is None


def test_shapes_keep_scalar_dynamic_and_missing_metadata_distinct():
    assert Edge(0, 0, 1, 0, ()).shape == ()
    assert Edge(0, 0, 1, 0, "dynamic").shape == "dynamic"
    assert Edge(0, 0, 1, 0, (None, "1..8"), dtype="f32").shape == (None, "1..8")
    assert Edge(0, 0, 1, 0).dtype is None


def test_rejects_duplicate_node_ids():
    with pytest.raises(ValueError, match="Duplicate node ID 1"):
        Graph([Node(1, "Input"), Node(1, "Output")], [])


@pytest.mark.parametrize(
    ("edge", "message"),
    [
        (Edge(2, 0, 1, 0), "missing node 2"),
        (Edge(0, 0, 2, 0), "missing node 2"),
        (Edge(0, -1, 1, 0), "output port -1"),
        (Edge(0, 0, 1, 1), "input port 1"),
    ],
)
def test_rejects_invalid_endpoints(edge, message):
    with pytest.raises(ValueError, match=message):
        Graph([Node(0, "Input"), Node(1, "Output", input_count=1)], [edge])


def test_validates_changes_to_graph():
    graph = Graph([Node(0, "Input"), Node(1, "Output")], [Edge(0, 0, 1, 0)])
    del graph.nodes[0]
    with pytest.raises(ValueError, match="missing node 0"):
        graph.validate()
