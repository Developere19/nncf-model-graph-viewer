import json

from examples.benchmark import main, residual_graph, synthetic_graph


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


def test_residual_benchmark_includes_long_port_preserving_skip_connections(tmp_path, capsys):
    graph = residual_graph(900)
    assert (len(graph.nodes), len(graph.edges)) == (900, 1348)
    assert any(edge.from_node == 0 and edge.to_node == 898 and edge.to_port == 1
               for edge in graph.edges)

    assert main([
        "--residual-nodes", "10", "--routing", "compact", "--timeout", "10",
        "--output", str(tmp_path / "residual.svg"),
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["input_nodes"], result["input_edges"]) == (10, 13)
