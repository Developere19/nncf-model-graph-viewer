import pytest

from model_graph_viewer.graph import Edge, Graph, HiddenConstant, Node
from model_graph_viewer.openvino_loader import graph_from_openvino, load_openvino_graph
from model_graph_viewer.passes import FocusNodes, HideConstants, HighlightNodes, apply_passes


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


def test_highlight_matches_every_exact_name_and_keeps_other_metadata():
    graph = Graph(
        [
            Node(0, "Add", name="sum"),
            Node(1, "Add", name="sum"),
            Node(2, "Add", {"broadcast": "numpy"}, name="sum2"),
            Node(3, "Add", name="Sum"),
        ],
        [],
    )
    graph.nodes[2].visualization.border_color = "blue"

    apply_passes(graph, [HighlightNodes(["sum", "absent"])])

    assert [node.visualization.border_color for node in graph.nodes.values()] == [
        "red", "red", "blue", None
    ]
    assert graph.nodes[2].attributes == {"broadcast": "numpy"}


def test_hides_constants_and_annotates_every_consumer_port():
    graph = Graph(
        [
            Node(0, "Parameter"),
            Node(1, "Constant"),
            Node(2, "Constant"),
            Node(3, "Add"),
            Node(4, "Add"),
        ],
        [
            Edge(0, 0, 3, 0),
            Edge(1, 0, 3, 2, (), dtype="i64"),
            Edge(2, 0, 3, 1, (4,), dtype="f32"),
            Edge(2, 0, 4, 1, (4,), dtype="f32"),
            Edge(3, 0, 4, 0),
        ],
    )

    apply_passes(graph, [HideConstants(), HideConstants()])

    assert set(graph.nodes) == {0, 3, 4}
    assert graph.edges == [Edge(0, 0, 3, 0), Edge(3, 0, 4, 0)]
    assert graph.nodes[3].visualization.hidden_constants == [
        HiddenConstant(2, (), "i64"),
        HiddenConstant(1, (4,), "f32", 2),
    ]
    assert graph.nodes[4].visualization.hidden_constants == [
        HiddenConstant(1, (4,), "f32", 2)
    ]


def test_multiple_ports_on_one_consumer_are_not_shared():
    graph = Graph(
        [Node(0, "Constant"), Node(1, "Add")],
        [Edge(0, 0, 1, 0), Edge(0, 0, 1, 1)],
    )

    apply_passes(graph, [HideConstants()])

    assert graph.nodes[1].visualization.hidden_constants == [
        HiddenConstant(0, None, None),
        HiddenConstant(1, None, None),
    ]


@pytest.mark.parametrize(
    ("attribute", "shape"),
    [("[2, ?, 1..8]", (2, None, "1..8")), ("[]", ()), ("[...]", "dynamic")],
)
def test_hidden_constants_use_available_node_attributes(attribute, shape):
    graph = Graph(
        [Node(0, "Constant", {"dtype": "fp32", "shape": attribute}), Node(1, "Add")],
        [Edge(0, 0, 1, 0)],
    )
    apply_passes(graph, [HideConstants()])
    assert graph.nodes[1].visualization.hidden_constants == [
        HiddenConstant(0, shape, "fp32"),
    ]


def test_hidden_constants_share_output_metadata_with_edges_that_lack_it():
    graph = Graph(
        [Node(0, "Constant", {"dtype": "i64"}), Node(1, "Add"), Node(2, "Add")],
        [Edge(0, 0, 1, 0, (2,), dtype="f32"), Edge(0, 0, 2, 0)],
    )
    apply_passes(graph, [HideConstants()])
    for node in graph.nodes.values():
        assert node.visualization.hidden_constants == [HiddenConstant(0, (2,), "f32", 0)]


def test_constant_with_a_remaining_connection_stays_visible():
    graph = Graph(
        [Node(0, "Parameter"), Node(1, "Constant"), Node(2, "Add")],
        [Edge(0, 0, 1, 0), Edge(1, 0, 2, 0)],
    )

    apply_passes(graph, [HideConstants()])

    assert set(graph.nodes) == {0, 1, 2}
    assert graph.edges == [Edge(0, 0, 1, 0)]


def test_transforms_do_not_change_openvino_model_or_ir(split_ir):
    import openvino as ov

    xml = split_ir.read_bytes()
    binary = split_ir.with_suffix(".bin").read_bytes()
    model = ov.Core().read_model(split_ir)
    before = graph_from_openvino(model)

    apply_passes(
        graph_from_openvino(model), [HideConstants(), HighlightNodes(["split"])]
    )

    assert graph_from_openvino(model).nodes == before.nodes
    assert graph_from_openvino(model).edges == before.edges
    assert load_openvino_graph(split_ir).nodes == before.nodes
    assert split_ir.read_bytes() == xml
    assert split_ir.with_suffix(".bin").read_bytes() == binary


def test_focus_keeps_an_original_port_neighborhood_in_both_directions():
    graph = Graph(
        [Node(i, "Add", name="seed" if i == 2 else str(i)) for i in range(5)],
        [Edge(0, 0, 1, 0), Edge(1, 1, 2, 0), Edge(1, 0, 2, 1), Edge(2, 0, 3, 0),
         Edge(3, 0, 4, 0)],
    )

    apply_passes(graph, [HighlightNodes(["seed"]), FocusNodes(["seed"], hops=1)])

    assert set(graph.nodes) == {1, 2, 3}
    assert graph.edges == [Edge(1, 1, 2, 0), Edge(1, 0, 2, 1), Edge(2, 0, 3, 0)]
    assert graph.nodes[2].visualization.border_color == "red"


def test_focus_zero_hops_keeps_all_exact_name_matches():
    graph = Graph(
        [Node(0, "Add", name="seed"), Node(1, "Add", name="seed"), Node(2, "Add", name="Seed")],
        [Edge(0, 0, 1, 0), Edge(1, 0, 2, 0)],
    )
    apply_passes(graph, [FocusNodes(["seed"], hops=0)])
    assert set(graph.nodes) == {0, 1}
    assert graph.edges == [Edge(0, 0, 1, 0)]


def test_focus_rejects_bad_options_and_missing_seeds():
    with pytest.raises(ValueError, match="at least one node name"):
        FocusNodes([])
    with pytest.raises(ValueError, match="nonnegative"):
        FocusNodes(["seed"], hops=-1)
    graph = Graph([Node(0, "Parameter", name="input")], [])
    with pytest.raises(ValueError, match="No nodes match focus names: seed"):
        apply_passes(graph, [FocusNodes(["seed"])])
    assert list(graph.nodes) == [0]


@pytest.mark.parametrize("hops", [1.5, 2.0, float("inf"), float("nan"), "2", True, None])
def test_focus_rejects_non_integer_radius_before_traversal(hops):
    with pytest.raises(ValueError, match="nonnegative integer"):
        FocusNodes(["seed"], hops=hops)
