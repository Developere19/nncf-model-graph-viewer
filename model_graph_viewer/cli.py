"""Command-line entry point for the graph viewer."""

import argparse
import sys
from collections.abc import Sequence
from math import isfinite
from pathlib import Path

from .api import visualize
from .passes import FocusNodes, GraphPass, HideConstants, HighlightNodes
from .renderer import DEFAULT_TIMEOUT, ROUTING_MODES


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and run the public visualization API."""
    parser = argparse.ArgumentParser(description="Render an OpenVINO IR graph as SVG.")
    parser.add_argument("--model", type=Path, required=True, help="OpenVINO IR XML file")
    parser.add_argument("--weights", type=Path, help="Override the model's sibling BIN")
    parser.add_argument("--output", type=Path, required=True, help="Destination SVG file")
    parser.add_argument(
        "--routing", choices=ROUTING_MODES, default="routed",
        help="Edge routing mode. Compact uses straight lines; polyline uses native dot.",
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
        help="Time limit for layout and SVG export (default: %(default)s seconds).",
    )
    parser.add_argument(
        "--pass",
        dest="passes",
        action="append",
        choices=("highlight", "hide-constants", "focus"),
        default=[],
        help="Visualization pass. Repeat to set the order of execution.",
    )
    parser.add_argument(
        "--highlight-name", action="append", default=[],
        help="Exact name to highlight. Repeat to select more nodes.",
    )
    parser.add_argument(
        "--focus-node", action="append", default=[],
        help="Exact node name to focus on. Repeat to select more nodes.",
    )
    parser.add_argument(
        "--focus-hops", type=int, help="Neighbor distance in the focus view (default: 2)."
    )
    options = parser.parse_args(argv)
    if options.output.suffix.lower() != ".svg":
        parser.error("--output must end in .svg.")
    if not isfinite(options.timeout) or options.timeout <= 0:
        parser.error("--timeout must be a positive, finite number of seconds.")
    if ("highlight" in options.passes) != bool(options.highlight_name):
        parser.error("--pass highlight and --highlight-name must be used together.")
    if ("focus" in options.passes) != bool(options.focus_node):
        parser.error("--pass focus and --focus-node must be used together.")
    if options.focus_hops is not None:
        if "focus" not in options.passes:
            parser.error("--focus-hops requires --pass focus.")
        if options.focus_hops < 0:
            parser.error("--focus-hops must be nonnegative.")

    configured: dict[str, GraphPass] = {
        "highlight": HighlightNodes(options.highlight_name),
        "hide-constants": HideConstants(),
    }
    if options.focus_node:
        hops = 2 if options.focus_hops is None else options.focus_hops
        configured["focus"] = FocusNodes(options.focus_node, hops=hops)

    passes = [configured[name] for name in options.passes]
    try:
        visualize(
            options.model, options.output, weights=options.weights,
            passes=passes, routing=options.routing, timeout=options.timeout,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
