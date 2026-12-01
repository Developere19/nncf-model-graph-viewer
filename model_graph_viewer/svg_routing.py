"""Route straight Graphviz edges around nodes in a layered SVG."""

from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from re import findall
from time import monotonic
from xml.etree import ElementTree as ET


_SVG = "{http://www.w3.org/2000/svg}"
_X, _Y = 0, 1
type Point = tuple[float, float]


@dataclass(frozen=True)
class _Box:
    name: str
    left: float
    top: float
    right: float
    bottom: float

    def crosses(self, start: Point, end: Point) -> bool:
        """Check the portion of a forward edge between the box's top and bottom."""
        top, bottom = max(start[_Y], self.top), min(end[_Y], self.bottom)
        if top >= bottom:
            return False
        left, right = sorted((_x_at(start, end, top), _x_at(start, end, bottom)))
        return left < self.right and right > self.left


@dataclass
class _Rank:
    top: float
    bottom: float
    boxes: list[_Box] = field(default_factory=list)

    def clear_lane(self, x: float) -> float:
        """Use the nearest open vertical lane, with clearance on both sides."""
        left, right = x, x
        for box in reversed(self.boxes):
            if box.left - 2 < left < box.right + 2:
                left = box.left - 2
        for box in self.boxes:
            if box.left - 2 < right < box.right + 2:
                right = box.right + 2
        return left if x - left <= right - x else right


def route_layered_svg(path: Path, *, deadline: float) -> None:
    """Detour obstructed forward edges through the gutters between node ranks."""
    document = ET.parse(path)
    graph = document.find(f"{_SVG}g[@class='graph']")
    ranks = _ranks(_node_boxes(graph))
    rank_by_node = {
        box.name: index for index, rank in enumerate(ranks) for box in rank.boxes
    }
    for edge_index, edge in enumerate(graph.findall(f"{_SVG}g[@class='edge']")):
        if monotonic() >= deadline:
            raise TimeoutError
        curve = edge.find(f".//{_SVG}path")
        arrow = edge.find(f".//{_SVG}polygon")
        if curve is None or arrow is None:
            continue
        points = _points(curve.attrib["d"])
        triangle = _points(arrow.attrib["points"])
        if len(points) != 4 or len(triangle) < 3:
            continue
        start, tip = points[0], triangle[1]
        if start[_Y] >= tip[_Y]:
            continue
        source, target = (
            end.split(":", 1)[0]
            for end in edge.findtext(f"{_SVG}title", "").split("->")
        )
        relevant = ranks[rank_by_node[source]:rank_by_node[target] + 1]
        if len(relevant) < 2 or not any(
            box.name not in (source, target) and box.crosses(start, tip)
            for rank in relevant for box in rank.boxes
        ):
            continue

        base = tuple((triangle[0][i] + triangle[2][i]) / 2 for i in (_X, _Y))
        length = hypot(tip[_X] - base[_X], tip[_Y] - base[_Y])
        half_width = hypot(triangle[0][_X] - base[_X], triangle[0][_Y] - base[_Y])
        shaft_end = (tip[_X], tip[_Y] - length)
        # Preserve source and destination attachment points. Switch lanes only
        # in the horizontal gaps, where the path cannot meet another node.
        lanes = [start[_X]]
        lanes.extend(
            rank.clear_lane(_x_at(start, tip, (rank.top + rank.bottom) / 2))
            for rank in relevant[1:-1]
        )
        lanes.append(tip[_X])
        route = [start]
        bend_limits = []
        for i, (left, right) in enumerate(zip(lanes, lanes[1:])):
            if left == right:
                continue
            lower, upper = relevant[i].bottom, relevant[i + 1].top
            gap_fraction = 0.30 + 0.05 * (edge_index % 9)
            y = lower + (upper - lower) * gap_fraction
            route.extend(((left, y), (right, y)))
            bend_limits.extend([min(y - lower, upper - y) / 2] * 2)
        route.append(shaft_end)
        curve.set("d", _rounded_path(route, bend_limits))
        left = (tip[_X] - half_width, shaft_end[_Y])
        right = (tip[_X] + half_width, shaft_end[_Y])
        arrow.set("points", " ".join(map(_point_text, (left, tip, right, left))))

    ET.register_namespace("", _SVG[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    document.write(path, encoding="utf-8", xml_declaration=True)


def _node_boxes(graph: ET.Element) -> list[_Box]:
    boxes = []
    for node in graph.findall(f"{_SVG}g[@class='node']"):
        polygon = node.find(f"{_SVG}polygon")
        x, y = zip(*_points(polygon.attrib["points"]))
        boxes.append(_Box(node.findtext(f"{_SVG}title", ""), min(x), min(y), max(x), max(y)))
    return boxes


def _ranks(boxes: list[_Box]) -> list[_Rank]:
    ranks: list[_Rank] = []
    for box in sorted(boxes, key=lambda box: box.top):
        if not ranks or box.top > ranks[-1].bottom:
            ranks.append(_Rank(box.top, box.bottom))
        rank = ranks[-1]
        rank.bottom = max(rank.bottom, box.bottom)
        rank.boxes.append(box)
    for rank in ranks:
        rank.boxes.sort(key=lambda box: box.left)
    return ranks


def _points(value: str) -> list[Point]:
    return [
        (float(x), float(y)) for x, y in
        findall(r"(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)", value)
    ]


def _x_at(start: Point, end: Point, y: float) -> float:
    return start[_X] + (end[_X] - start[_X]) * (y - start[_Y]) / (end[_Y] - start[_Y])


def _point_text(point: Point) -> str:
    return f"{point[_X]:.2f},{point[_Y]:.2f}"


def _rounded_path(route: list[Point], bend_limits: list[float]) -> str:
    commands = [f"M{_point_text(route[0])}"]
    for before, corner, after, limit in zip(route, route[1:], route[2:], bend_limits):
        incoming = hypot(before[_X] - corner[_X], before[_Y] - corner[_Y])
        outgoing = hypot(after[_X] - corner[_X], after[_Y] - corner[_Y])
        distance = min(4.0, limit, incoming / 2, outgoing / 2)
        if distance <= 0:
            commands.append(f"L{_point_text(corner)}")
            continue

        # All three quadratic points stay inside the empty gap between ranks.
        entry = tuple(c + (p - c) * distance / incoming for c, p in zip(corner, before))
        exit = tuple(c + (n - c) * distance / outgoing for c, n in zip(corner, after))
        commands.extend((f"L{_point_text(entry)}", f"Q{_point_text(corner)} {_point_text(exit)}"))
    commands.append(f"L{_point_text(route[-1])}")
    return " ".join(commands)
