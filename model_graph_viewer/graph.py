"""Framework-independent graph types used by loaders, passes, and renderers."""

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass, field
from typing import Literal

# None means metadata is missing, "dynamic" means the rank is unknown, and an
# empty tuple is a scalar. A None dimension has no known bound.
type TensorShape = tuple[int | str | None, ...] | Literal["dynamic"] | None


def format_tensor_shape(shape: TensorShape) -> str:
    """Render a shape without conflating unknown rank, missing shape, and scalar."""
    if shape is None:
        return "shape unavailable"
    if shape == "dynamic":
        return "[...]"
    dimensions = ", ".join("?" if dim is None else str(dim) for dim in shape)
    return f"[{dimensions}]"


@dataclass(frozen=True, slots=True)
class HiddenConstant:
    """Tensor metadata shown at a consumer input after hiding its edge."""

    input_port: int
    shape: TensorShape
    dtype: str | None
    shared_node_id: int | None = None


@dataclass(slots=True)
class Visualization:
    """Display properties that are separate from operation attributes."""

    border_color: str | None = None
    hidden_constants: list[HiddenConstant] = field(default_factory=list)


@dataclass(slots=True)
class Node:
    """A graph-local operation identified independently of its display name."""

    node_id: int
    node_type: str
    attributes: dict[str, str] = field(default_factory=dict)
    _: KW_ONLY
    name: str = ""
    input_count: int | None = None
    output_count: int | None = None
    visualization: Visualization = field(default_factory=Visualization)


@dataclass(frozen=True, slots=True)
class Edge:
    """A directed tensor connection between two operation ports."""

    from_node: int
    from_port: int
    to_node: int
    to_port: int
    shape: TensorShape = None
    _: KW_ONLY
    dtype: str | None = None


class Graph:
    """A mutable visualization graph with indexed nodes and port-level edges."""

    def __init__(self, nodes: Iterable[Node], edges: Iterable[Edge]) -> None:
        self.nodes: dict[int, Node] = {}
        for node in nodes:
            if node.node_id in self.nodes:
                raise ValueError(f"Duplicate node ID {node.node_id}.")
            self.nodes[node.node_id] = node
        self.edges = list(edges)
        self.validate()

    def validate(self) -> None:
        """Check node IDs, port bounds, and a single value at each input."""
        incoming: set[tuple[int, int]] = set()
        for node_id, node in self.nodes.items():
            if node.node_id != node_id:
                raise ValueError(f"Node {node.node_id} is indexed as {node_id}.")
            for count in (node.input_count, node.output_count):
                if count is not None and count < 0:
                    raise ValueError(f"Negative port count on node {node_id}.")
            for constant in node.visualization.hidden_constants:
                self._reserve_input(incoming, node_id, constant.input_port)

        for edge in self.edges:
            self._validate_port(edge.from_node, edge.from_port, "output")
            self._reserve_input(incoming, edge.to_node, edge.to_port)

    def _reserve_input(
        self, incoming: set[tuple[int, int]], node_id: int, port: int
    ) -> None:
        self._validate_port(node_id, port, "input")
        endpoint = (node_id, port)
        if endpoint in incoming:
            raise ValueError(f"Multiple values for input port {port} on node {node_id}.")
        incoming.add(endpoint)

    def _validate_port(
        self, node_id: int, port: int, direction: Literal["input", "output"]
    ) -> None:
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError(f"Edge refers to missing node {node_id}.")
        count = node.input_count if direction == "input" else node.output_count
        if (
            type(port) is not int or port < 0
            or (count is not None and port >= count)
        ):
            raise ValueError(f"Invalid {direction} port {port} on node {node_id}.")
