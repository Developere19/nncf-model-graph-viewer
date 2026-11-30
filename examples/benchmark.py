"""Time the graph viewer stages on an OpenVINO model or a generated DAG."""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from model_graph_viewer.api import apply_passes, load_graph, render_svg
from model_graph_viewer.graph import Edge, Graph, Node
from model_graph_viewer.passes import GraphPass, HideConstants, HighlightNodes


@dataclass(frozen=True)
class BenchmarkResult:
    """Graph size and elapsed wall time at each pipeline stage."""

    input_nodes: int
    input_edges: int
    output_nodes: int
    output_edges: int
    load_and_extract_seconds: float
    transform_seconds: float
    render_and_export_seconds: float
    svg_bytes: int


def run_benchmark(
    build_graph: Callable[[], Graph],
    output: Path,
    passes: Iterable[GraphPass] = (),
) -> BenchmarkResult:
    """Measure the same operations used by the viewer's public API."""
    start = perf_counter()
    graph = build_graph()
    loaded = perf_counter()
    input_nodes, input_edges = len(graph.nodes), len(graph.edges)
    apply_passes(graph, passes)
    transformed = perf_counter()
    render_svg(graph, output)
    rendered = perf_counter()

    return BenchmarkResult(
        input_nodes, input_edges, len(graph.nodes), len(graph.edges),
        loaded - start, transformed - loaded, rendered - transformed,
        output.stat().st_size,
    )


def synthetic_graph(size: int) -> Graph:
    """Build a layered graph with data paths and shared Constants."""
    if size < 1:
        raise ValueError("Synthetic graph size must be positive.")
    width = 40
    nodes: list[Node] = []
    edges: list[Edge] = []
    for node_id in range(size):
        column = node_id % width
        if column == 0:
            nodes.append(Node(node_id, "Constant", input_count=0, output_count=1))
        elif node_id < width:
            nodes.append(Node(node_id, "Parameter", input_count=0, output_count=1))
        else:
            uses_constant = column % 5 == 0
            nodes.append(
                Node(node_id, "Add", input_count=2 if uses_constant else 1, output_count=1)
            )
            edges.append(Edge(node_id - width, 0, node_id, 0, (1, 16), dtype="f32"))
            if uses_constant:
                edges.append(Edge(node_id - column, 0, node_id, 1, (16,), dtype="f32"))
    return Graph(nodes, edges)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a benchmark and write its result as machine-readable JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="OpenVINO IR XML file")
    source.add_argument("--synthetic-nodes", type=int, help="Size of a generated graph")
    parser.add_argument("--output", type=Path, required=True, help="Destination SVG")
    parser.add_argument("--hide-constants", action="store_true")
    parser.add_argument("--highlight-name", action="append", default=[])
    options = parser.parse_args(argv)
    passes: list[GraphPass] = []
    if options.hide_constants:
        passes.append(HideConstants())
    if options.highlight_name:
        passes.append(HighlightNodes(options.highlight_name))

    def build_graph() -> Graph:
        if options.model is not None:
            return load_graph(options.model)
        return synthetic_graph(options.synthetic_nodes)

    try:
        result = run_benchmark(build_graph, options.output, passes)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
