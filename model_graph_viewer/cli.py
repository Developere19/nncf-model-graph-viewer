"""Command-line entry point for the graph viewer."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .api import visualize
from .passes import GraphPass, HideConstants, HighlightNodes


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and run the public visualization API."""
    parser = argparse.ArgumentParser(description="Render an OpenVINO IR graph as SVG.")
    parser.add_argument("--model", type=Path, required=True, help="OpenVINO IR XML file")
    parser.add_argument("--weights", type=Path, help="Override the model's sibling BIN")
    parser.add_argument("--output", type=Path, required=True, help="Destination SVG file")
    parser.add_argument(
        "--pass",
        dest="passes",
        action="append",
        choices=("highlight", "hide-constants"),
        default=[],
        help="Visualization pass. Repeat to set the order of execution.",
    )
    parser.add_argument(
        "--highlight-name", action="append", default=[],
        help="Exact name to highlight. Repeat to select more nodes.",
    )
    options = parser.parse_args(argv)
    if options.output.suffix.lower() != ".svg":
        parser.error("--output must end in .svg.")
    if ("highlight" in options.passes) != bool(options.highlight_name):
        parser.error("--pass highlight and --highlight-name must be used together.")

    passes: list[GraphPass] = [
        HighlightNodes(options.highlight_name) if name == "highlight" else HideConstants()
        for name in options.passes
    ]
    try:
        visualize(options.model, options.output, weights=options.weights, passes=passes)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
