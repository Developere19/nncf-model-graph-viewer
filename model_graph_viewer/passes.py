"""Visualization transformations over the portable graph."""

from collections.abc import Iterable
from typing import Protocol

from .graph import Graph


class GraphPass(Protocol):
    """A transformation that updates a visualization graph in place."""

    def apply(self, graph: Graph) -> None:
        """Apply the transformation to the supplied graph."""


def apply_passes(graph: Graph, passes: Iterable[GraphPass] = ()) -> Graph:
    """Apply passes in iterable order and return the same graph."""
    for transformation in passes:
        transformation.apply(graph)
        graph.validate()
    return graph


class HighlightNodes:
    """Mark each node whose name exactly matches a configured name."""

    def __init__(self, names: Iterable[str]) -> None:
        self.names = frozenset((names,) if isinstance(names, str) else names)

    def apply(self, graph: Graph) -> None:
        """Set a red border on matching nodes."""
        for node in graph.nodes.values():
            if node.name in self.names:
                node.visualization.border_color = "red"
