from xml.etree import ElementTree as ET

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
    assert highlighted.find("svg:polygon[@stroke='red']", SVG) is not None


def test_missing_dot_preserves_existing_svg(tmp_path, monkeypatch):
    output = tmp_path / "existing.svg"
    output.write_text("original", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(RenderError, match="'dot' was not found"):
        render_svg(Graph([Node(0, "Parameter")], []), output)

    assert output.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [output]


def test_rejects_bad_output_paths(tmp_path):
    graph = Graph([], [])
    with pytest.raises(RenderError, match="Expected an .svg"):
        render_svg(graph, tmp_path / "output.xml")
    with pytest.raises(RenderError, match="Output directory does not exist"):
        render_svg(graph, tmp_path / "missing" / "output.svg")


def test_compact_layout_preserves_directions_ports_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "_COMPACT_EDGE_THRESHOLD", 1)
    graph = Graph(
        [Node(0, "Split"), Node(1, "Add")],
        [Edge(0, 0, 1, 1, (4,), dtype="f32"), Edge(0, 1, 1, 0)],
    )

    svg = ET.parse(render_svg(graph, tmp_path / "compact.svg"))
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
