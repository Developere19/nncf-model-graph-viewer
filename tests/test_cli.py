import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from model_graph_viewer import cli
from model_graph_viewer.passes import HideConstants, HighlightNodes


def test_module_cli_generates_a_transformed_svg(split_ir, tmp_path):
    svg = tmp_path / "CLI output.svg"
    command = [
        sys.executable, "-m", "model_graph_viewer",
        "--model", str(split_ir), "--output", str(svg),
        "--pass", "hide-constants", "--pass", "highlight",
        "--highlight-name", "split", "--highlight-name", "sum",
    ]

    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert len(ET.parse(svg).findall(".//svg:polygon[@stroke='red']", ns)) == 2


def test_cli_preserves_order_when_calling_api(monkeypatch):
    seen = []

    def fake_visualize(model, output, *, weights, passes, routing, timeout):
        assert routing == "polyline"
        assert timeout == 2.5
        seen.extend(passes)

    monkeypatch.setattr(cli, "visualize", fake_visualize)

    assert cli.main([
        "--model", "input.xml", "--output", "output.svg",
        "--routing", "polyline", "--timeout", "2.5",
        "--pass", "highlight", "--pass", "hide-constants", "--highlight-name", "node",
    ]) == 0
    assert [type(transformation) for transformation in seen] == [
        HighlightNodes, HideConstants
    ]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--pass", "unknown"], "invalid choice"),
        (["--pass", "highlight"], "--highlight-name must be used together"),
        (["--highlight-name", "sum"], "--highlight-name must be used together"),
        (["--output", "graph.png"], "--output must end in .svg"),
        (["--timeout", "nan"], "--timeout must be a positive"),
        (["--timeout", "0"], "--timeout must be a positive"),
        (["--pass", "focus"], "--focus-node must be used together"),
        (["--focus-hops", "0"], "--focus-hops requires --pass focus"),
        (["--pass", "focus", "--focus-node", "split", "--focus-hops", "-1"],
         "--focus-hops must be nonnegative"),
    ],
)
def test_cli_reports_invalid_arguments(flags, message, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["--model", "input.xml", "--output", "graph.svg", *flags])
    assert result.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_reports_load_and_output_errors(split_ir, tmp_path, capsys):
    assert cli.main(["--model", "missing.xml", "--output", "graph.svg"]) == 1
    assert "Model file does not exist" in capsys.readouterr().err
    output = tmp_path / "missing" / "graph.svg"
    assert cli.main(["--model", str(split_ir), "--output", str(output)]) == 1
    assert "Output directory does not exist" in capsys.readouterr().err


def test_cli_focuses_with_configurable_hop_limit(split_ir, tmp_path):
    svg = tmp_path / "focused.svg"
    assert cli.main([
        "--model", str(split_ir), "--output", str(svg),
        "--pass", "hide-constants", "--pass", "focus",
        "--focus-node", "split", "--focus-hops", "0",
    ]) == 0
    result = ET.parse(svg)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert len(result.findall(".//svg:g[@class='node']", ns)) == 1
    assert result.findall(".//svg:g[@class='edge']", ns) == []
