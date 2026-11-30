from examples.generate_split_model import build_split_model
from model_graph_viewer.openvino_loader import graph_from_openvino
from model_graph_viewer.passes import HideConstants, apply_passes


def test_split_example_exercises_parallel_edges_and_shared_constants():
    graph = graph_from_openvino(build_split_model())
    nodes = {node.name: node for node in graph.nodes.values()}
    split = nodes["split_features"].node_id
    combine = nodes["combine_branches"].node_id
    shared = nodes["shared_bias"].node_id

    assert {
        (edge.from_port, edge.to_port)
        for edge in graph.edges if (edge.from_node, edge.to_node) == (split, combine)
    } == {(1, 0), (0, 1)}

    apply_passes(graph, [HideConstants()])

    for name in ("biased_combined", "biased_branch"):
        annotation, = nodes[name].visualization.hidden_constants
        assert (annotation.input_port, annotation.shared_node_id) == (1, shared)
