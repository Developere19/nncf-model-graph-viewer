"""Render portable graphs to SVG using the Graphviz dot layout engine."""

from collections import defaultdict
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import graphviz
from graphviz.backend import CalledProcessError, ExecutableNotFound

from .graph import Graph, HiddenConstant, Node, TensorShape
from .svg_routing import route_layered_svg


type Routing = Literal["routed", "compact"]


_FILLS = {
    "Parameter": "#EDEADE",
    "Result": "#EDEADE",
    "Input": "#EDEADE",
    "Output": "#EDEADE",
    "Constant": "#FFD54F",
    "MatMul": "#90CAF9",
    "Add": "#D6C8EE",
}
_COMPACT_EDGE_THRESHOLD = 1500


class RenderError(ValueError):
    """A graph could not be exported to its SVG destination."""


def render_svg(
    graph: Graph, output: str | Path, *, routing: Routing = "routed"
) -> Path:
    """Render a directed graph and atomically replace the destination SVG."""
    destination = Path(output)
    if destination.suffix.lower() != ".svg":
        raise RenderError(f"Expected an .svg output path, got '{destination}'.")
    if not destination.parent.is_dir():
        raise RenderError(f"Output directory does not exist: '{destination.parent}'.")
    if routing not in ("routed", "compact"):
        raise RenderError(f"Unknown routing mode: '{routing}'.")

    graph.validate()
    large = len(graph.edges) >= _COMPACT_EDGE_THRESHOLD
    dot = _build_dot(graph, straight=large or routing == "compact")
    try:
        with TemporaryDirectory(prefix=".graph-", dir=destination.parent) as temp:
            svg = Path(temp).resolve() / "graph.svg"
            dot.render(
                filename="graph.gv", directory=svg.parent, outfile=svg, cleanup=True
            )
            if large and routing == "routed":
                route_layered_svg(svg)
            svg.replace(destination)
    except ExecutableNotFound as error:
        raise RenderError("Graphviz 'dot' was not found on PATH.") from error
    except CalledProcessError as error:
        message = f"Graphviz could not render '{destination}': {error}"
        raise RenderError(message) from error
    except OSError as error:
        raise RenderError(f"Cannot write '{destination}': {error}") from error
    return destination


def _build_dot(graph: Graph, *, straight: bool = False) -> graphviz.Digraph:
    dot = graphviz.Digraph(engine="dot", format="svg", strict=False)
    dot.attr(rankdir="TB", outputorder="edgesfirst")
    if straight:
        # Long skip connections across hundreds of ranks make detailed
        # routing expensive. Tooltips also avoid extra ranks for edge labels.
        dot.attr(splines="line", nslimit="0.01", nslimit1="1", mclimit="0.2")
        dot.attr(remincross="false")
    else:
        dot.attr(splines="polyline")
    dot.node_attr.update(shape="plain", fontsize="10", fontname="Arial")
    dot.edge_attr.update(arrowsize="0.55", fontsize="9", fontname="Arial", color="#64748B")

    inputs: dict[int, set[int]] = defaultdict(set)
    outputs: dict[int, set[int]] = defaultdict(set)
    for edge in graph.edges:
        outputs[edge.from_node].add(edge.from_port)
        inputs[edge.to_node].add(edge.to_port)

    for node in graph.nodes.values():
        inputs[node.node_id].update(
            constant.input_port for constant in node.visualization.hidden_constants
        )
        input_ports = (
            range(node.input_count) if node.input_count is not None
            else sorted(inputs[node.node_id])
        )
        output_ports = (
            range(node.output_count) if node.output_count is not None
            else sorted(outputs[node.node_id])
        )
        dot.node(
            f"n{node.node_id}", id=f"node-{node.node_id}",
            label=_node_label(node, input_ports, output_ports),
        )
    for index, edge in enumerate(graph.edges):
        attributes = {"id": f"edge-{index}"}
        if edge.shape is not None or edge.dtype is not None:
            label = graphviz.escape(_tensor_label(edge.dtype, edge.shape))
            attributes["tooltip" if straight else "label"] = label
        dot.edge(
            f"n{edge.from_node}:out_{edge.from_port}",
            f"n{edge.to_node}:in_{edge.to_port}",
            **attributes,
        )
    return dot


def _node_label(
    node: Node, inputs: range | list[int], outputs: range | list[int]
) -> str:
    border = escape(node.visualization.border_color or "#64748B")
    fill = _FILLS.get(node.node_type, "#F5F7FA")
    rows = [_port_row("in", inputs)]
    header = f"<B>{_label_text(node.node_type)}</B> · #{node.node_id}"
    if node.name:
        header += f"<BR/>{_label_text(node.name)}"
    rows.append(f'<TR><TD BGCOLOR="{fill}">{header}</TD></TR>')
    details = [
        f"{name}: {value}" for name, value in node.attributes.items()
    ] + [_constant_label(constant) for constant in node.visualization.hidden_constants]
    for detail in details:
        rows.append(f'<TR><TD ALIGN="LEFT">{_label_text(detail)}</TD></TR>')
    rows.append(_port_row("out", outputs))
    return (
        f'<<TABLE BORDER="2" COLOR="{border}" CELLBORDER="0" CELLSPACING="0" '
        f'CELLPADDING="4" BGCOLOR="#FFFFFF">{"".join(rows)}</TABLE>>'
    )


def _label_text(value: str) -> str:
    # Graphviz expands backslash sequences even in HTML-like label text.
    literal = value.replace("\\", "\\\\").expandtabs(4)
    lines = literal.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "<BR/>".join(escape(line) for line in lines)


def _port_row(direction: str, ports: range | list[int]) -> str:
    if not ports:
        return ""
    cells = "".join(
        f'<TD PORT="{direction}_{port}">{direction} {port}</TD>' for port in ports
    )
    return (
        '<TR><TD CELLPADDING="0"><TABLE BORDER="0" CELLBORDER="1" '
        f'CELLSPACING="0" CELLPADDING="3" COLOR="#CBD5E1"><TR>{cells}</TR>'
        '</TABLE></TD></TR>'
    )


def _constant_label(constant: HiddenConstant) -> str:
    label = f"[{constant.input_port}]: {_tensor_label(constant.dtype, constant.shape)}"
    if constant.shared_node_id is not None:
        label += f" (shared: {constant.shared_node_id})"
    return label


def _tensor_label(dtype: str | None, shape: TensorShape) -> str:
    if shape is None:
        dimensions = " (shape unavailable)"
    elif shape == "dynamic":
        dimensions = "[...]"
    else:
        dimensions = ", ".join("?" if dim is None else str(dim) for dim in shape)
        dimensions = f"[{dimensions}]"
    return f"{dtype or '?'}{dimensions}"
