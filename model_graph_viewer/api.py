"""Public Python entry points for the model graph viewer."""

from collections.abc import Iterable
from pathlib import Path

from .graph import Graph
from .openvino_loader import ModelLoadError, load_openvino_graph
from .passes import GraphPass, apply_passes
from .renderer import DEFAULT_TIMEOUT, RenderError, Routing, render_svg


__all__ = [
    "ModelLoadError",
    "RenderError",
    "apply_passes",
    "load_graph",
    "render_svg",
    "visualize",
]


def load_graph(model: str | Path, *, weights: str | Path | None = None) -> Graph:
    """Load an OpenVINO IR file as a portable visualization graph."""
    return load_openvino_graph(model, weights=weights)


def visualize(
    model: str | Path,
    output: str | Path,
    *,
    weights: str | Path | None = None,
    passes: Iterable[GraphPass] = (),
    routing: Routing = "routed",
    timeout: float = DEFAULT_TIMEOUT,
) -> Path:
    """Load a model, apply the selected passes, and write its SVG."""
    graph = load_graph(model, weights=weights)
    apply_passes(graph, passes)
    return render_svg(graph, output, routing=routing, timeout=timeout)
