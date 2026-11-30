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
