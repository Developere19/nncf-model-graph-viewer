import pytest

from model_graph_viewer.graph import Edge, Graph, HiddenConstant, Node, Visualization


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


def test_graph_rejects_multiple_producers_at_one_input():
    nodes = [Node(0, "Parameter"), Node(1, "Parameter"), Node(2, "Relu", input_count=1)]
    with pytest.raises(ValueError, match="Multiple values for input port 0 on node 2"):
        Graph(nodes, [Edge(0, 0, 2, 0), Edge(1, 0, 2, 0)])


@pytest.mark.parametrize("port", [-1, 4, 0.5])
def test_graph_rejects_hidden_annotations_for_invalid_ports(port):
    hidden = Visualization(hidden_constants=[HiddenConstant(port, None, None)])
    with pytest.raises(ValueError, match="Invalid input port"):
        Graph([Node(0, "Add", input_count=1, visualization=hidden)], [])


def test_graph_rejects_hidden_annotation_on_a_connected_input():
    hidden = Visualization(hidden_constants=[HiddenConstant(0, None, None)])
    nodes = [Node(0, "Parameter"), Node(1, "Add", input_count=1, visualization=hidden)]
    with pytest.raises(ValueError, match="Multiple values for input port 0 on node 1"):
        Graph(nodes, [Edge(0, 0, 1, 0)])


def test_graph_rejects_two_hidden_annotations_at_one_input():
    hidden = Visualization(hidden_constants=[HiddenConstant(0, None, None)] * 2)
    with pytest.raises(ValueError, match="Multiple values for input port 0 on node 0"):
        Graph([Node(0, "Add", input_count=1, visualization=hidden)], [])
