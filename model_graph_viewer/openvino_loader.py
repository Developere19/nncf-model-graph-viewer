"""Convert OpenVINO IR into the viewer's framework-independent graph."""

from pathlib import Path

import openvino as ov

from .graph import Edge, Graph, Node, TensorShape, format_tensor_shape


class ModelLoadError(ValueError):
    """An input file could not be loaded as OpenVINO IR."""


def load_openvino_graph(
    model_path: str | Path, *, weights: str | Path | None = None
) -> Graph:
    """Read an IR model and lower its top-level operations into a graph."""
    xml = Path(model_path)
    if xml.suffix.lower() != ".xml":
        raise ModelLoadError(f"Expected an OpenVINO IR .xml file, got '{xml}'.")
    if not xml.is_file():
        raise ModelLoadError(f"Model file does not exist: '{xml}'.")

    binary = Path(weights) if weights is not None else xml.with_suffix(".bin")
    if weights is not None:
        if binary.suffix.lower() != ".bin":
            raise ModelLoadError(f"Expected an OpenVINO IR .bin file, got '{binary}'.")
        if not binary.is_file():
            raise ModelLoadError(f"Weights file does not exist: '{binary}'.")

    try:
        core = ov.Core()
        model = core.read_model(xml, binary if binary.is_file() else None)
    except (OSError, RuntimeError) as error:
        binary_note = (
            f"using weights '{binary}'"
            if binary.is_file()
            else f"with no weights at '{binary}'"
        )
        raise ModelLoadError(f"Cannot read '{xml}' {binary_note}: {error}") from error
    return graph_from_openvino(model)


def graph_from_openvino(model: ov.Model) -> Graph:
    """Read topology and display metadata without compiling the model."""
    operations = model.get_ordered_ops()
    ids = {op.get_instance_id(): index for index, op in enumerate(operations)}
    nodes = []
    edges = []
    for node_id, operation in enumerate(operations):
        nodes.append(
            Node(
                node_id,
                operation.get_type_name(),
                _operation_attributes(operation),
                name=operation.get_friendly_name(),
                input_count=operation.get_input_size(),
                output_count=operation.get_output_size(),
            )
        )
        for port in operation.inputs():
            source = port.get_source_output()
            edges.append(
                Edge(
                    ids[source.get_node().get_instance_id()],
                    source.get_index(),
                    node_id,
                    port.get_index(),
                    _tensor_shape(source.get_partial_shape()),
                    dtype=_element_type(source),
                )
            )

    return Graph(nodes, edges)


def _operation_attributes(operation: ov.Node) -> dict[str, str]:
    operation_type = operation.get_type_name()
    if operation_type == "Constant":
        # Use the output descriptor. Accessing Constant data can copy weights.
        output = operation.output(0)
        return {
            "dtype": _element_type(output) or "unknown",
            "shape": format_tensor_shape(_tensor_shape(output.get_partial_shape())),
        }
    attributes = {name: str(value) for name, value in operation.get_attributes().items()}
    if operation_type == "Parameter":
        shape = _tensor_shape(operation.output(0).get_partial_shape())
        attributes["shape"] = format_tensor_shape(shape)
    return attributes


def _tensor_shape(shape: ov.PartialShape) -> TensorShape:
    if shape.rank.is_dynamic:
        return "dynamic"
    dimensions: list[int | str | None] = []
    for dimension in shape:
        if dimension.is_static:
            dimensions.append(dimension.get_length())
        else:
            bounds = str(dimension)
            dimensions.append(None if bounds == "?" else bounds)
    return tuple(dimensions)


def _element_type(output: ov.Output) -> str | None:
    name = output.get_element_type().get_type_name()
    return None if name == "dynamic" else name
