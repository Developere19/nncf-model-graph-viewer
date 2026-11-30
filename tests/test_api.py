from xml.etree import ElementTree as ET

import pytest

from model_graph_viewer.api import (
    ModelLoadError,
    apply_passes,
    load_graph,
    render_svg,
    visualize,
)
from model_graph_viewer.passes import HideConstants, HighlightNodes


def test_visualize_loads_ir_and_runs_required_passes(split_ir, tmp_path):
    baseline = visualize(split_ir, tmp_path / "baseline.svg")
    transformed = visualize(
        split_ir,
        tmp_path / "transformed.svg",
        passes=[HideConstants(), HighlightNodes(["split"])],
    )
    ns = {"svg": "http://www.w3.org/2000/svg"}
    original = ET.parse(baseline)
    simplified = ET.parse(transformed)

    assert len(original.findall(".//svg:g[@class='node']", ns)) == 6
    assert len(simplified.findall(".//svg:g[@class='node']", ns)) == 5
    assert "[1]: i64[]" in simplified.findall(".//svg:text", ns)[-1].text or any(
        item.text == "[1]: i64[]" for item in simplified.findall(".//svg:text", ns)
    )
    assert simplified.find(".//svg:polygon[@stroke='red']", ns) is not None


def test_api_can_run_stages_separately(split_ir, tmp_path):
    graph = load_graph(split_ir)
    assert apply_passes(graph) is graph
    destination = tmp_path / "graph.svg"

    assert render_svg(graph, destination) == destination
    assert destination.is_file()


def test_a_load_failure_does_not_create_output(tmp_path):
    destination = tmp_path / "graph.svg"
    with pytest.raises(ModelLoadError, match="Model file does not exist"):
        visualize(tmp_path / "missing.xml", destination)
    assert not destination.exists()
