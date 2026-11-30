"""Visualization transformations over the portable graph."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Protocol

from .graph import Edge, Graph, HiddenConstant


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


class HideConstants:
    """Inline Constant metadata at consumers and hide the original edges."""

    def apply(self, graph: Graph) -> None:
        """Replace each visible Constant output edge with an input annotation."""
        constants = {
            node_id for node_id, node in graph.nodes.items()
            if node.node_type == "Constant"
        }
        if not constants:
            return

        consumers: dict[int, set[int]] = defaultdict(set)
        for edge in graph.edges:
            if edge.from_node in constants:
                consumers[edge.from_node].add(edge.to_node)

        remaining_edges: list[Edge] = []
        connected_constants: set[int] = set()
        for edge in graph.edges:
            if edge.from_node not in constants:
                remaining_edges.append(edge)
                if edge.to_node in constants:
                    connected_constants.add(edge.to_node)
                continue

            shared_id = (
                edge.from_node if len(consumers[edge.from_node]) > 1 else None
            )
            target = graph.nodes[edge.to_node]
            target.visualization.hidden_constants.append(
                HiddenConstant(edge.to_port, edge.shape, edge.dtype, shared_id)
            )

        graph.edges = remaining_edges
        for node_id in constants - connected_constants:
            del graph.nodes[node_id]
