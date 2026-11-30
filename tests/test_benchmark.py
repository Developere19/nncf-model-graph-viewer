import json

from examples.benchmark import main, synthetic_graph


def test_synthetic_graph_has_layer_edges_and_shared_constants():
    graph = synthetic_graph(81)

    assert len(graph.nodes) == 81
    assert len(graph.edges) == 46
    assert sum(edge.from_node == 40 for edge in graph.edges) == 7
    graph.validate()


def test_benchmark_reports_stage_timings_and_counts(split_ir, tmp_path, capsys):
    svg = tmp_path / "benchmark.svg"
    assert main([
        "--model", str(split_ir), "--output", str(svg), "--hide-constants",
    ]) == 0
    result = json.loads(capsys.readouterr().out)

    assert (result["input_nodes"], result["input_edges"]) == (6, 6)
    assert (result["output_nodes"], result["output_edges"]) == (5, 5)
    assert result["svg_bytes"] == svg.stat().st_size
    assert all(value >= 0 for key, value in result.items() if key.endswith("_seconds"))
