"""Edge-local coordinates on an equilateral publication viewport."""

from dataclasses import dataclass
import math

from ...report.boxes import Box
from ...report.ratio_grid import _extent, _span


SIDES = ("bottom", "right", "left")
EDGE_KINDS = {"TriangleEdge", "TriangleTicks", "TriangleTitle"}


@dataclass(frozen=True)
class EdgeFrame:
    """Positive X follows increasing fractions, positive Y points outwards."""

    viewport: Box
    origin: tuple[float, float]
    tangent: tuple[float, float]

    @classmethod
    def from_viewport(cls, viewport, side):
        corners = (
            (viewport.x, viewport.bottom),
            (viewport.right, viewport.bottom),
            (viewport.x + viewport.w / 2, viewport.y),
        )
        i = SIDES.index(side)
        a, b = corners[i], corners[(i + 1) % 3]
        return cls(
            viewport, a, ((b[0] - a[0]) / viewport.w, (b[1] - a[1]) / viewport.w)
        )

    @property
    def angle(self):
        # Text stays upright even when the scale increases from right to left.
        u, v = self.tangent
        return round((math.degrees(math.atan2(-v, u)) + 90) % 180 - 90, 10)

    def point(self, x, y):
        u, v = self.tangent
        return self.origin[0] + u * x - v * y, self.origin[1] + v * x + u * y

    def axes_point(self, x, y):
        """Map a point on the edge grid to the native barycentric axes."""
        px, py = self.point(x, y)
        box = self.viewport
        return (px - box.x) / box.w, (box.bottom - py) / box.h

    def local(self, x, y):
        u, v = self.tangent
        dx, dy = x - self.origin[0], y - self.origin[1]
        return u * dx + v * dy, -v * dx + u * dy

    def corners(self, box):
        return (
            self.point(box.x, box.y),
            self.point(box.right, box.y),
            self.point(box.right, box.bottom),
            self.point(box.x, box.bottom),
        )


def _band_box(cid, node, grid, edge_width):
    """Both modular axes begin at the edge's zero-percent vertex."""
    mw, mh, cell, gutter = grid

    def interval(key, dim, mark, module):
        start, size = node[key], node[dim]
        count = round(module / cell)
        if type(start) is not int or start < 0:
            raise ValueError(f"{cid}: expected non-negative local grid offsets")
        try:
            steps, normalized = _extent(size, mark, count, start % (count + 1))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{cid}: invalid {dim}={size}") from exc
        if steps < 1 or normalized != size:
            raise ValueError(f"{cid}: invalid {dim}={size}")
        return _span(start, steps, count, cell, gutter)

    if node["w"] == "edge":
        if type(node["x"]) is not int or node["x"] != 0:
            raise ValueError(f"{cid}: full-edge bands require x=0")
        x, w = 0, edge_width
    else:
        x, w = interval("x", "w", "C", mw)
    y, h = interval("y", "h", "R", mh)
    return Box(x, y, w, h)


def resolve_edges(plan, nodes, viewport):
    """Resolve each side's modular grid at its vertex, independent of page gutters."""
    slots = plan["components"]
    canvas = slots["FG01"]["box"]
    colors = plan["appearance"]["colors"]
    edges = {}
    parts = {}
    for cid, node in nodes.items():
        if node["kind"] == "TriangleEdge":
            side = node["side"]
            if (
                side not in SIDES
                or side in edges
                or node["parent"] != plan["axes"]["axtri"]["cid"]
            ):
                raise ValueError(f"{cid}: invalid or duplicate triangle side {side}")
            edges[side] = cid
        else:
            parent = node["parent"]
            if nodes.get(parent, {}).get("kind") != "TriangleEdge":
                raise ValueError(f"{cid}: expected a triangle edge parent")
            children = parts.setdefault(parent, {})
            role = "ticks" if node["kind"] == "TriangleTicks" else "title"
            if role in children:
                raise ValueError(f"{cid}: duplicate {role} on {parent}")
            children[role] = cid
    if set(edges) != set(SIDES):
        raise ValueError("Triangle requires bottom, right and left edges")

    def require(ok, cid, reason):
        if not ok:
            raise ValueError(f"{cid}: {reason}")

    plan["triangle_edges"] = {}
    for side, cid in edges.items():
        node = nodes[cid]
        children = parts.get(cid, {})
        require(set(children) == {"ticks", "title"}, cid, "expected ticks and title")
        frame = EdgeFrame.from_viewport(viewport, side)
        root = slots[node["parent"]]["spec"]
        width = root.get("side")
        if width is None:
            width = (
                root["w"]
                if math.isclose(viewport.w, slots[node["parent"]]["box"].w)
                else "edge"
            )
        slots[cid] = dict(
            spec={**node, "x": 0, "y": 0, "w": width, "h": "0R0"},
            box=Box(0, 0, viewport.w, 0),
            frame=frame,
            position=f"{node['parent']} / {frame.angle:g}°",
            size=f"{width} × 0R0",
            label=node["label"],
            color=colors[node["color"]],
            edge="above",
        )
        for key in children.values():
            child = nodes[key]
            box = _band_box(key, child, plan["grid"], viewport.w)
            span = width if child["w"] == "edge" else child["w"]
            require(box.right <= viewport.w + 1e-6, key, "extends past the edge")
            corners = frame.corners(box)
            if child["kind"] == "TriangleTitle" and child["w"] == "edge":
                # Empty outer tips of a rotated title guide can cross the page.
                # Keep the full text centerline and the outer midpoint on canvas.
                mid = box.y + box.h / 2
                corners = (
                    *corners[:2],
                    frame.point(0, mid),
                    frame.point(box.w, mid),
                    frame.point(box.w / 2, box.bottom),
                )
            require(
                all(
                    -1e-6 <= x <= canvas.w + 1e-6 and -1e-6 <= y <= canvas.h + 1e-6
                    for x, y in corners
                ),
                key,
                "extends outside the canvas",
            )
            slots[key] = dict(
                spec=child,
                box=box,
                frame=frame,
                position=f"{cid} +({child['x']}, {child['y']})",
                size=f"{span} × {child['h']}",
                label=child["label"],
                color=colors[child["color"]],
                edge="inside",
            )
        plan["triangle_edges"][side] = {"frame": cid, **children}
