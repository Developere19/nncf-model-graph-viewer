"""Visualization transformations over the portable graph."""

from collections import defaultdict, deque
from collections.abc import Iterable
from numbers import Integral
from typing import Protocol

from .graph import Edge, Graph, HiddenConstant, TensorShape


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
        metadata: dict[tuple[int, int], tuple[TensorShape, str | None]] = {}
        for edge in graph.edges:
            if edge.from_node in constants:
                consumers[edge.from_node].add(edge.to_node)
                key = (edge.from_node, edge.from_port)
                shape, dtype = metadata.get(key, (None, None))
                metadata[key] = (
                    shape if shape is not None else edge.shape,
                    dtype or edge.dtype,
                )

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
            source = graph.nodes[edge.from_node]
            shape, dtype = metadata[edge.from_node, edge.from_port]
            if edge.shape is not None:
                shape = edge.shape
            if shape is None:
                shape = _constant_shape_attribute(source.attributes.get("shape", ""))
            dtype = edge.dtype or dtype or source.attributes.get("dtype")
            dtype = dtype or source.attributes.get("element_type")
            target.visualization.hidden_constants.append(
                HiddenConstant(edge.to_port, shape, dtype, shared_id)
            )

        graph.edges = remaining_edges
        for node_id in constants - connected_constants:
            del graph.nodes[node_id]


def _constant_shape_attribute(value: str) -> TensorShape:
    """Read the display shape on a Constant built without edge metadata."""
    shape = value.strip()
    if not shape.startswith("[") or not shape.endswith("]"):
        return None
    content = shape[1:-1].strip()
    if not content:
        return ()
    if content == "...":
        return "dynamic"
    dimensions: list[int | str | None] = []
    for token in content.split(","):
        dim = token.strip()
        if not dim:
            return None
        if dim in ("?", "-1"):
            dimensions.append(None)
        else:
            dimensions.append(int(dim) if dim.isdecimal() else dim)
    return tuple(dimensions)


class FocusNodes:
    """Keep nodes within a hop limit of named operations."""

    def __init__(self, names: Iterable[str], *, hops: int = 2) -> None:
        self.names = frozenset((names,) if isinstance(names, str) else names)
        if not self.names:
            raise ValueError("Provide at least one node name to focus on.")
        if isinstance(hops, bool) or not isinstance(hops, Integral) or hops < 0:
            raise ValueError("Focus hops must be a nonnegative integer.")
        self.hops = int(hops)

    def apply(self, graph: Graph) -> None:
        """Find neighbors in both directions and retain their original edges."""
        visible = {
            node_id for node_id, node in graph.nodes.items() if node.name in self.names
        }
        if not visible:
            names = ", ".join(sorted(self.names))
            raise ValueError(f"No nodes match focus names: {names}.")

        neighbors: dict[int, set[int]] = defaultdict(set)
        for edge in graph.edges:
            neighbors[edge.from_node].add(edge.to_node)
            neighbors[edge.to_node].add(edge.from_node)

        queue = deque((node_id, 0) for node_id in visible)
        while queue:
            node_id, distance = queue.popleft()
            if distance == self.hops:
                continue
            for connected in neighbors[node_id] - visible:
                visible.add(connected)
                queue.append((connected, distance + 1))

        graph.nodes = {
            node_id: node for node_id, node in graph.nodes.items() if node_id in visible
        }
        graph.edges = [
            edge for edge in graph.edges
            if edge.from_node in visible and edge.to_node in visible
        ]
