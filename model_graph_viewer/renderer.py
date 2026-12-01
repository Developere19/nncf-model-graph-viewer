"""Render portable graphs to SVG using the Graphviz dot layout engine."""

from collections import defaultdict
from html import escape
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from typing import BinaryIO, Literal
from xml.etree import ElementTree as ET

import graphviz

from .graph import Graph, HiddenConstant, Node, TensorShape, format_tensor_shape
from .svg_routing import route_layered_svg


type Routing = Literal["routed", "compact", "polyline"]
ROUTING_MODES = ("routed", "compact", "polyline")
DEFAULT_TIMEOUT = 120.0


_FILLS = {
    "Parameter": "#EDEADE",
    "Result": "#EDEADE",
    "Input": "#EDEADE",
    "Output": "#EDEADE",
    "Constant": "#FFD54F",
    "MatMul": "#90CAF9",
    "Add": "#D6C8EE",
}
_LAYERED_EDGE_THRESHOLD = 1500
_LAYERED_NODE_THRESHOLD = 512
_SVG = "{http://www.w3.org/2000/svg}"


class RenderError(ValueError):
    """A graph could not be exported to its SVG destination."""


def render_svg(
    graph: Graph, output: str | Path, *,
    routing: Routing = "routed", timeout: float = DEFAULT_TIMEOUT,
) -> Path:
    """Render a directed graph and atomically replace the destination SVG."""
    destination = Path(output)
    if destination.suffix.lower() != ".svg":
        raise RenderError(f"Expected an .svg output path, got '{destination}'.")
    if not destination.parent.is_dir():
        raise RenderError(f"Output directory does not exist: '{destination.parent}'.")
    if routing not in ROUTING_MODES:
        raise RenderError(f"Unknown routing mode: '{routing}'.")
    if (
        isinstance(timeout, bool) or not isinstance(timeout, (int, float))
        or not isfinite(timeout) or timeout <= 0
    ):
        raise RenderError("Render timeout must be a positive, finite number of seconds.")

    deadline = monotonic() + timeout
    graph.validate()
    # A deep sparse graph can be costly even with relatively few edges.
    layered = routing == "routed" and (
        len(graph.edges) >= _LAYERED_EDGE_THRESHOLD
        or len(graph.nodes) >= _LAYERED_NODE_THRESHOLD
    )
    dot = _build_dot(
        graph, straight=layered or routing == "compact", curved=routing == "routed",
    )
    try:
        with TemporaryDirectory(prefix=".graph-", dir=destination.parent) as temp:
            svg = Path(temp) / "graph.svg"
            source = dot.source.encode("utf-8")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            with svg.open("wb") as stream:
                _run_dot(source, stream, remaining)
            if layered:
                route_layered_svg(svg, deadline=deadline)
            _round_node_boxes(svg)
            if monotonic() >= deadline:
                raise TimeoutError
            svg.replace(destination)
    except (TimeoutError, subprocess.TimeoutExpired) as error:
        raise RenderError(
            f"Render timed out after {timeout:g}s for '{destination}'. "
            "Increase the timeout or select compact routing."
        ) from error
    except subprocess.CalledProcessError as error:
        details = (error.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RenderError(f"Graphviz could not render '{destination}': {details}") from error
    except ET.ParseError as error:
        raise RenderError(f"Graphviz returned invalid SVG for '{destination}': {error}") from error
    except OSError as error:
        raise RenderError(f"Cannot write '{destination}': {error}") from error
    return destination


def _run_dot(source: bytes, stream: BinaryIO, timeout: float) -> None:
    try:
        subprocess.run(
            ["dot", "-Tsvg"], input=source, stdout=stream, stderr=subprocess.PIPE,
            timeout=timeout, check=True,
        )
    except FileNotFoundError as error:
        raise RenderError("Graphviz 'dot' was not found on PATH.") from error


def _round_node_boxes(svg: Path) -> None:
    document = ET.parse(svg)
    for node in document.findall(f".//{_SVG}g[@class='node']"):
        # The outer table draws a background and a border before its cells.
        for box in node.findall(f"{_SVG}polygon")[:2]:
            points = box.attrib.pop("points").split()
            x, y = zip(*(map(float, point.split(",")) for point in points))
            left, top = min(x), min(y)
            box.tag = f"{_SVG}rect"
            box.attrib.update(
                x=f"{left:.2f}", y=f"{top:.2f}", width=f"{max(x) - left:.2f}",
                height=f"{max(y) - top:.2f}", rx="4",
            )
    ET.register_namespace("", _SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    document.write(svg, encoding="utf-8", xml_declaration=True)


def _build_dot(
    graph: Graph, *, straight: bool = False, curved: bool = False,
) -> graphviz.Digraph:
    dot = graphviz.Digraph(engine="dot", format="svg", strict=False)
    dot.attr(rankdir="TB", outputorder="edgesfirst")
    if straight:
        # Long skip connections across hundreds of ranks make detailed
        # routing expensive. Tooltips also avoid extra ranks for edge labels.
        dot.attr(splines="line", nslimit="0.01", nslimit1="1", mclimit="0.2")
        dot.attr(remincross="false")
    else:
        dot.attr(splines="spline" if curved else "polyline")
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
        return f"{dtype or '?'} ({format_tensor_shape(shape)})"
    return f"{dtype or '?'}{format_tensor_shape(shape)}"
