import openvino as ov
import pytest
from openvino import opset13 as ops

from model_graph_viewer.openvino_loader import (
    ModelLoadError,
    graph_from_openvino,
    load_openvino_graph,
)


def test_loads_ir_topology_with_reversed_parallel_edges(split_ir):
    graph = load_openvino_graph(split_ir)
    by_name = {node.name: node for node in graph.nodes.values()}
    split = by_name["split"]
    add = by_name["sum"]
    ports = [
        (edge.from_port, edge.to_port)
        for edge in graph.edges
        if (edge.from_node, edge.to_node) == (split.node_id, add.node_id)
    ]

    assert (split.input_count, split.output_count) == (2, 2)
    assert ports == [(1, 0), (0, 1)]
    assert by_name["data"].node_type == "Parameter"
    assert sum(node.node_type == "Result" for node in graph.nodes.values()) == 2


def test_duplicate_friendly_names_are_not_operation_identities():
    parameter = ops.parameter([1], ov.Type.f32, name="duplicate")
    relu = ops.relu(parameter, name="duplicate")
    graph = graph_from_openvino(ov.Model([relu], [parameter]))
    matches = [node for node in graph.nodes.values() if node.name == "duplicate"]

    assert [node.node_type for node in matches] == ["Parameter", "Relu"]
    assert graph.edges[0].from_node == matches[0].node_id
    assert graph.edges[0].to_node == matches[1].node_id


def test_supports_differently_named_weights(split_ir):
    weights = split_ir.with_suffix(".bin").rename(split_ir.with_name("weights.bin"))
    assert load_openvino_graph(split_ir, weights=weights).edges


def test_reports_expected_weights_when_required_bin_is_missing(split_ir):
    split_ir.with_suffix(".bin").unlink()
    with pytest.raises(ModelLoadError, match="test_split.bin"):
        load_openvino_graph(split_ir)


def test_accepts_weightless_ir(tmp_path):
    data = ops.parameter([1], ov.Type.f32)
    xml = tmp_path / "weightless.xml"
    ov.serialize(ov.Model([ops.relu(data)], [data]), xml)
    xml.with_suffix(".bin").unlink()

    assert len(load_openvino_graph(xml).nodes) == 3


def test_reports_invalid_input_paths(split_ir, tmp_path):
    with pytest.raises(ModelLoadError, match="Expected an OpenVINO IR .xml file"):
        load_openvino_graph(tmp_path / "model.onnx")
    with pytest.raises(ModelLoadError, match="Model file does not exist"):
        load_openvino_graph(tmp_path / "missing.xml")
    with pytest.raises(ModelLoadError, match="Weights file does not exist"):
        load_openvino_graph(split_ir, weights=tmp_path / "missing.bin")
    corrupt = tmp_path / "corrupt.xml"
    corrupt.write_text("invalid XML", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Cannot read"):
        load_openvino_graph(corrupt)


def test_extracts_operation_and_edge_metadata_from_serialized_ir(split_ir):
    graph = load_openvino_graph(split_ir)
    by_name = {node.name: node for node in graph.nodes.values()}
    split = by_name["split"]
    inputs = {edge.to_port: edge for edge in graph.edges if edge.to_node == split.node_id}

    assert split.attributes["num_splits"] == "2"
    assert by_name["data"].attributes["shape"] == "[1..8, 4]"
    assert inputs[0].shape == ("1..8", 4)
    assert inputs[0].dtype == "f32"
    assert inputs[1].shape == ()
    assert inputs[1].dtype == "i64"
    assert by_name["axis"].attributes == {"dtype": "i64", "shape": "[]"}


@pytest.mark.parametrize(
    ("partial_shape", "element_type", "shape", "dtype", "display"),
    [
        (ov.PartialShape.dynamic(), ov.Type.dynamic, "dynamic", None, "[...]"),
        (ov.PartialShape([-1, 4]), ov.Type.f32, (None, 4), "f32", "[?, 4]"),
        (ov.PartialShape([]), ov.Type.f32, (), "f32", "[]"),
    ],
)
def test_tensor_shapes_on_nodes_and_edges(partial_shape, element_type, shape, dtype, display):
    data = ops.parameter(partial_shape, element_type)
    graph = graph_from_openvino(ov.Model([data.output(0)], [data]))

    assert graph.edges[0].shape == shape
    assert graph.edges[0].dtype == dtype
    assert graph.nodes[0].attributes["shape"] == display
