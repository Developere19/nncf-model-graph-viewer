from xml.etree import ElementTree as ET
import re
import subprocess

import pytest

from model_graph_viewer import renderer
from model_graph_viewer.graph import Edge, Graph, Node
from model_graph_viewer.passes import HideConstants, HighlightNodes, apply_passes
from model_graph_viewer.renderer import RenderError, render_svg


SVG = {"svg": "http://www.w3.org/2000/svg"}


def test_svg_preserves_ports_metadata_and_highlighting(tmp_path):
    graph = Graph(
        [
            Node(0, "Split", name="split"),
            Node(1, "Custom<Add>", {"extra": "a & b"}, name="sum <1>"),
            Node(2, "Constant"),
        ],
        [
            Edge(0, 1, 1, 0, (None, 2), dtype="f32"),
            Edge(0, 0, 1, 1),
            Edge(2, 0, 1, 2, (), dtype="i64"),
        ],
    )
    apply_passes(graph, [HideConstants(), HighlightNodes(["sum <1>"])])

    result = ET.parse(render_svg(graph, tmp_path / "figure.svg"))
    assert result.getroot().tag == f"{{{SVG['svg']}}}svg"
    labels = [element.text for element in result.findall(".//svg:text", SVG)]
    assert "Custom<Add>" in labels
    assert "sum <1>" in labels
    assert "extra: a & b" in labels
    assert "f32[?, 2]" in labels
    assert "[2]: i64[]" in labels
    assert "in 2" in labels
    edges = result.findall(".//svg:g[@class='edge']", SVG)
    assert {edge.findtext("svg:title", namespaces=SVG) for edge in edges} == {
        "n0:out_1->n1:in_0",
        "n0:out_0->n1:in_1",
    }
    assert all(edge.find("svg:polygon", SVG) is not None for edge in edges)
    highlighted = result.find(".//svg:g[@id='node-1']", SVG)
    assert highlighted.find("svg:rect[@stroke='red'][@rx='4']", SVG) is not None
    ordinary = result.find(".//svg:g[@id='node-0']", SVG)
    assert ordinary.find("svg:rect[@stroke='#64748b'][@rx='4']", SVG) is not None


def test_missing_dot_preserves_existing_svg(tmp_path, monkeypatch):
    output = tmp_path / "existing.svg"
    output.write_text("original", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(RenderError, match="'dot' was not found"):
        render_svg(Graph([Node(0, "Parameter")], []), output)

    assert output.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [output]


def test_svg_displays_literal_backslashes_and_multiline_attributes(tmp_path):
    node = Node(
        0, r"Custom\N", {r"key\G": r"literal\n & <foo>" + "\nsecond line"},
        name=r"block\N" + "\\",
    )
    result = ET.parse(render_svg(Graph([node], []), tmp_path / "literal.svg"))
    labels = [element.text for element in result.findall(".//svg:text", SVG)]

    assert r"Custom\N" in labels
    assert node.name in labels
    assert r"key\G: literal\n & <foo>" in labels
    assert "second line" in labels


def test_rejects_bad_output_paths(tmp_path):
    graph = Graph([], [])
    with pytest.raises(RenderError, match="Expected an .svg"):
        render_svg(graph, tmp_path / "output.xml")
    with pytest.raises(RenderError, match="Output directory does not exist"):
        render_svg(graph, tmp_path / "missing" / "output.svg")


def test_compact_layout_preserves_directions_ports_and_metadata(tmp_path, monkeypatch):
    graph = Graph(
        [Node(0, "Split"), Node(1, "Add")],
        [Edge(0, 0, 1, 1, (4,), dtype="f32"), Edge(0, 1, 1, 0)],
    )

    svg = ET.parse(render_svg(graph, tmp_path / "compact.svg", routing="compact"))
    edges = svg.findall(".//svg:g[@class='edge']", SVG)

    assert {edge.findtext("svg:title", namespaces=SVG) for edge in edges} == {
        "n0:out_0->n1:in_1",
        "n0:out_1->n1:in_0",
    }
    assert all(edge.find(".//svg:polygon", SVG) is not None for edge in edges)
    assert any(
        tag.get("{http://www.w3.org/1999/xlink}title") == "f32[4]"
        for tag in edges[0].iter()
    )


def test_large_routing_detours_skip_edge_around_unrelated_node(tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "_LAYERED_NODE_THRESHOLD", 3)
    graph = Graph(
        [Node(i, "Add", name=f"operation/{i}") for i in range(3)],
        [Edge(0, 0, 1, 0), Edge(1, 0, 2, 0), Edge(0, 0, 2, 1)],
    )
    compact = ET.parse(render_svg(graph, tmp_path / "compact.svg", routing="compact"))
    routed = ET.parse(render_svg(graph, tmp_path / "routed.svg"))
    path_query = ".//svg:g[@id='edge-2']/svg:path"

    def points(value):
        return [
            tuple(map(float, coordinate.split(",")))
            for coordinate in re.findall(r"-?\d+(?:\.\d+)?,-?\d+(?:\.\d+)?", value)
        ]

    def intersects_box(tree):
        obstacle = tree.find(".//svg:g[@id='node-1']/svg:rect", SVG)
        left, top, width, height = (
            float(obstacle.attrib[key]) for key in ("x", "y", "width", "height")
        )
        edge = tree.find(path_query, SVG)
        # A rounded bend is contained by its control triangle in a rank gap.
        path = points(edge.attrib["d"])
        if "C" in edge.attrib["d"]:
            path = [path[0], path[-1]]
        for (x1, y1), (x2, y2) in zip(path, path[1:]):
            for step in range(101):
                x = x1 + (x2 - x1) * step / 100
                y = y1 + (y2 - y1) * step / 100
                if left < x < left + width and top < y < top + height:
                    return True
        return False

    compact_path = compact.find(path_query, SVG).attrib["d"]
    routed_path = routed.find(path_query, SVG).attrib["d"]
    assert " Q" in routed_path
    assert points(compact_path)[0] == points(routed_path)[0]
    assert intersects_box(compact)
    assert not intersects_box(routed)
    assert routed.findtext(".//svg:g[@id='edge-2']/svg:title", namespaces=SVG) == (
        "n0:out_0->n2:in_1"
    )
    arrow_query = ".//svg:g[@id='edge-2']/svg:polygon"
    assert points(routed.find(arrow_query, SVG).attrib["points"])[1] == (
        points(compact.find(arrow_query, SVG).attrib["points"])[1]
    )


def test_timeout_reports_failure_and_preserves_existing_svg(tmp_path, monkeypatch):
    def slow_dot(command, *, input, stdout, stderr, timeout, check):
        assert command == ["dot", "-Tsvg"]
        assert 0 < timeout <= 1
        stdout.write(b"<partial")
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(renderer.subprocess, "run", slow_dot)
    output = tmp_path / "existing.svg"
    output.write_text("original", encoding="utf-8")
    with pytest.raises(RenderError, match="timed out after 1s"):
        render_svg(Graph([Node(0, "Parameter")], []), output, timeout=1)
    assert output.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [output]
