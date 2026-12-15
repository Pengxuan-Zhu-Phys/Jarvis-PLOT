"""Three boxes and the ink they must contain.

Coordinates use a top-left origin, x to the right and y down. A box
``(x, y, w, h)`` occupies ``[x, x+w) × [y, y+h)``. Touching edges are
legal. Comparisons allow at most ``1e-6 pt`` of floating-point noise.

Ink comes from the operations that will be painted. A viewport clip
limits the visible union of data marks. It is not a substitute for
measuring those marks, and it cannot hide a label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .ops import AlphaOp, CircleOp, ClipOp, PDFOp, ImageOp, LineOp, PathOp, RectOp, TextOp, DATA_ROLES, VIEWPORT_ROLE

TOLERANCE = 1e-6
# ReportLab's default miter limit. Joins are included up to this cap.
MITER_LIMIT = 10.0


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    space: str = "local"

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass(frozen=True)
class Primitive:
    """One measured mark. ``raw`` ignores clips. ``visible`` is what remains.

    ``concealed`` is true when opacity removes the mark. The raw bounds stay
    so a transparent group cannot hide an overflow.
    """

    role: str
    raw: Box
    visible: Box | None
    data: bool = False
    concealed: bool = False
    operation: Any = None


def contains(outer: Box, inner: Box, tol: float = TOLERANCE) -> bool:
    return (
        inner.x >= outer.x - tol
        and inner.y >= outer.y - tol
        and inner.right <= outer.right + tol
        and inner.bottom <= outer.bottom + tol
    )


def overlaps(left: Box, right: Box, tol: float = TOLERANCE) -> bool:
    """Positive-area overlap. Shared edges do not count."""
    return (
        left.x < right.right - tol
        and right.x < left.right - tol
        and left.y < right.bottom - tol
        and right.y < left.bottom - tol
    )


def translate(box: Box, dx: float, dy: float, space: str | None = None) -> Box:
    return Box(box.x + dx, box.y + dy, box.w, box.h, space or box.space)


def union(boxes: list[Box] | tuple[Box, ...]) -> Box | None:
    items = [box for box in boxes if box is not None and box.w >= 0 and box.h >= 0]
    if not items:
        return None
    x0 = min(box.x for box in items)
    y0 = min(box.y for box in items)
    x1 = max(box.right for box in items)
    y1 = max(box.bottom for box in items)
    return Box(x0, y0, x1 - x0, y1 - y0, items[0].space)


def intersection(left: Box, right: Box) -> Box | None:
    x0 = max(left.x, right.x)
    y0 = max(left.y, right.y)
    x1 = min(left.right, right.right)
    y1 = min(left.bottom, right.bottom)
    if x1 - x0 <= TOLERANCE or y1 - y0 <= TOLERANCE:
        return None
    return Box(x0, y0, x1 - x0, y1 - y0, left.space)


def as_dict(box: Box | None) -> dict[str, float] | None:
    if box is None:
        return None
    return {"x": box.x, "y": box.y, "w": box.w, "h": box.h}


# ``None`` means no clip is active. An empty intersection is a different
# state: the child stays measurable and contributes no visible ink.
_EMPTY_CLIP = object()


def measure_ink(operations: tuple[Any, ...] | list[Any], fonts) -> tuple[tuple[Primitive, ...], Box | None, str | None]:
    """Return primitives, the visible union, and an error code.

    An unknown operation yields ``REPORT_UNKNOWN_GEOMETRY``. Empty input
    yields an empty union, which callers store as ``null``.
    """
    primitives: list[Primitive] = []
    error = _walk(tuple(operations), fonts, None, 1.0, primitives)
    if error:
        return tuple(primitives), None, error
    visible = union([item.visible for item in primitives if item.visible is not None])
    return tuple(primitives), visible, None


def _walk(operations: tuple[Any, ...], fonts, clip: Box | None, opacity: float, sink: list[Primitive]) -> str | None:
    for operation in operations:
        if isinstance(operation, AlphaOp):
            child_opacity = opacity * float(operation.alpha)
            error = _walk(tuple(operation.operations), fonts, clip, child_opacity, sink)
            if error:
                return error
            continue
        if isinstance(operation, ClipOp):
            if operation.w < -TOLERANCE or operation.h < -TOLERANCE:
                return "REPORT_UNKNOWN_GEOMETRY"
            local = Box(operation.x, operation.y, operation.w, operation.h)
            # Only a viewport limits the visible union. Any other clip keeps
            # the raw child bounds in the union so it cannot hide a label.
            child_clip = clip
            if operation.role == VIEWPORT_ROLE:
                if clip is _EMPTY_CLIP:
                    child_clip = _EMPTY_CLIP
                elif clip is None:
                    child_clip = local
                else:
                    crossed = intersection(clip, local)
                    child_clip = crossed if crossed is not None else _EMPTY_CLIP
            error = _walk(tuple(operation.operations), fonts, child_clip, opacity, sink)
            if error:
                return error
            continue
        raw = _bounds(operation, fonts)
        if raw == "unknown":
            return "REPORT_UNKNOWN_GEOMETRY"
        if raw is None:
            continue
        if not isinstance(raw, Box):
            return "REPORT_UNKNOWN_GEOMETRY"
        if not all(math.isfinite(v) for v in (raw.x, raw.y, raw.w, raw.h)):
            return "REPORT_UNKNOWN_GEOMETRY"
        data = getattr(operation, "role", "mark") in DATA_ROLES
        concealed = opacity <= TOLERANCE
        visible: Box | None
        if concealed or clip is _EMPTY_CLIP:
            visible = None
        elif clip is None:
            visible = raw
        else:
            visible = intersection(raw, clip)
        sink.append(Primitive(getattr(operation, "role", "mark"), raw, visible, data, concealed, operation))
    return None


def _bounds(operation: Any, fonts) -> Box | None | str:
    if isinstance(operation, TextOp):
        return _text_bounds(operation, fonts)
    if isinstance(operation, LineOp):
        return _line_bounds(operation.x0, operation.y0, operation.x1, operation.y1, operation.stroke)
    if isinstance(operation, RectOp):
        pad = operation.stroke_width / 2 if operation.stroke else 0.0
        if operation.w < -TOLERANCE or operation.h < -TOLERANCE:
            return "unknown"
        return Box(operation.x - pad, operation.y - pad, operation.w + 2 * pad, operation.h + 2 * pad)
    if isinstance(operation, CircleOp):
        pad = operation.stroke_width / 2 if operation.stroke else 0.0
        reach = operation.radius + pad
        if operation.radius < -TOLERANCE:
            return "unknown"
        return Box(operation.cx - reach, operation.cy - reach, reach * 2, reach * 2)
    if isinstance(operation, PathOp):
        return _path_bounds(operation)
    if isinstance(operation, (ImageOp, PDFOp)):
        if operation.w < -TOLERANCE or operation.h < -TOLERANCE:
            return "unknown"
        return Box(operation.x, operation.y, operation.w, operation.h)
    return "unknown"


def _text_bounds(operation: TextOp, fonts) -> Box | None | str:
    if operation.text == "":
        return None
    outline = fonts.outline(operation.font, operation.size, operation.text, registered=operation.registered)
    if outline is None:
        return None
    if outline == "missing":
        return "unknown"
    xmin, ymin, xmax, ymax = outline
    ascent = fonts.ascent_of(operation.font, operation.size, registered=operation.registered)
    top = operation.y + ascent - ymax
    bottom = operation.y + ascent - ymin
    if operation.vertical:
        return Box(operation.x + ascent - ymax, operation.y - xmax, ymax - ymin, xmax - xmin)
    return Box(operation.x + xmin, top, max(0.0, xmax - xmin), max(0.0, bottom - top))


def _line_bounds(x0: float, y0: float, x1: float, y1: float, stroke: float) -> Box:
    """Butt caps. A centerline with no stroke has no thickness."""
    if stroke <= TOLERANCE:
        x = min(x0, x1)
        y = min(y0, y1)
        return Box(x, y, abs(x1 - x0), abs(y1 - y0))
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    half = stroke / 2
    if length <= TOLERANCE:
        return Box(x0 - half, y0 - half, stroke, stroke)
    nx = -dy / length * half
    ny = dx / length * half
    points = (
        (x0 + nx, y0 + ny),
        (x0 - nx, y0 - ny),
        (x1 + nx, y1 + ny),
        (x1 - nx, y1 - ny),
    )
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return Box(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def stroke_hits_box(x0: float, y0: float, x1: float, y1: float, stroke: float, box: Box, tol: float = TOLERANCE) -> bool:
    """True when a butt-capped stroke enters the box interior.

    The axis-aligned bounds of the stroke can overlap a label while the
    painted segment misses it. Shared edges do not count.
    """
    if stroke <= tol:
        return _segment_hits_box(x0, y0, x1, y1, box, tol)
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    half = stroke / 2
    if length <= tol:
        return overlaps(Box(x0 - half, y0 - half, stroke, stroke), box, tol)
    nx = -dy / length * half
    ny = dx / length * half
    corners = (
        (x0 + nx, y0 + ny),
        (x0 - nx, y0 - ny),
        (x1 - nx, y1 - ny),
        (x1 + nx, y1 + ny),
    )
    return _convex_hits_aabb(corners, box, tol)


def _segment_hits_box(x0: float, y0: float, x1: float, y1: float, box: Box, tol: float) -> bool:
    """Liang–Barsky against the open interior of ``box``."""
    xmin = box.x + tol
    xmax = box.right - tol
    ymin = box.y + tol
    ymax = box.bottom - tol
    if xmax <= xmin or ymax <= ymin:
        return False
    dx = x1 - x0
    dy = y1 - y0
    pairs = ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0))
    enter = 0.0
    leave = 1.0
    for direction, distance in pairs:
        if abs(direction) <= tol:
            if distance < 0:
                return False
            continue
        hit = distance / direction
        if direction < 0:
            if hit > leave:
                return False
            if hit > enter:
                enter = hit
        else:
            if hit < enter:
                return False
            if hit < leave:
                leave = hit
    return enter <= leave


def _convex_hits_aabb(points: tuple[tuple[float, float], ...], box: Box, tol: float) -> bool:
    axes = [(1.0, 0.0), (0.0, 1.0)]
    ring = points + (points[0],)
    for start, end in zip(ring, ring[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length <= tol:
            continue
        axes.append((-dy / length, dx / length))
    rect = ((box.x, box.y), (box.right, box.y), (box.right, box.bottom), (box.x, box.bottom))

    def project(axis, vertices):
        values = [vertex[0] * axis[0] + vertex[1] * axis[1] for vertex in vertices]
        return min(values), max(values)

    for axis in axes:
        left_0, left_1 = project(axis, points)
        right_0, right_1 = project(axis, rect)
        if left_1 <= right_0 + tol or right_1 <= left_0 + tol:
            return False
    return True


def _path_bounds(operation: PathOp) -> Box | None | str:
    if len(operation.points) < 2:
        return None
    boxes = []
    points = operation.points
    limit = operation.stroke * MITER_LIMIT / 2 if operation.stroke > TOLERANCE else 0.0
    for start, end in zip(points, points[1:]):
        boxes.append(_line_bounds(start[0], start[1], end[0], end[1], operation.stroke if not operation.fill else max(operation.stroke, 0.0)))
    if operation.close and len(points) > 2:
        boxes.append(_line_bounds(points[-1][0], points[-1][1], points[0][0], points[0][1], operation.stroke))
    if operation.fill:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        boxes.append(Box(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
    if operation.stroke > TOLERANCE and len(points) >= 3:
        boxes.extend(_miter_spikes(points, operation.stroke, operation.close, limit))
    return union(boxes)


def _miter_spikes(points: tuple[tuple[float, float], ...], stroke: float, close: bool, limit: float) -> list[Box]:
    if limit <= TOLERANCE:
        return []
    chain = list(points)
    if close:
        chain.append(points[0])
        chain.append(points[1])
    spikes = []
    half = stroke / 2
    for index in range(1, len(chain) - 1):
        ax, ay = chain[index - 1]
        bx, by = chain[index]
        cx, cy = chain[index + 1]
        in_x, in_y = bx - ax, by - ay
        out_x, out_y = cx - bx, cy - by
        in_len = math.hypot(in_x, in_y)
        out_len = math.hypot(out_x, out_y)
        if in_len <= TOLERANCE or out_len <= TOLERANCE:
            continue
        in_x, in_y = in_x / in_len, in_y / in_len
        out_x, out_y = out_x / out_len, out_y / out_len
        dot = max(-1.0, min(1.0, in_x * out_x + in_y * out_y))
        # A straight join adds nothing beyond the segment bounds.
        if dot > 0.999:
            continue
        sin_half = math.sqrt(max(0.0, (1.0 - dot) / 2.0))
        if sin_half <= 1e-4:
            continue
        miter = half / sin_half
        reach = min(miter, limit)
        bis_x = in_x + out_x
        bis_y = in_y + out_y
        bis_len = math.hypot(bis_x, bis_y)
        if bis_len <= TOLERANCE:
            continue
        px = bx + bis_x / bis_len * reach
        py = by + bis_y / bis_len * reach
        spikes.append(Box(px, py, 0.0, 0.0))
    return spikes


def visible_box(operations: tuple[Any, ...] | list[Any], fonts) -> Box | None:
    _primitives, visible, error = measure_ink(operations, fonts)
    if error:
        return None
    return visible


def text_region_escape(ink: Box | None, region: Box, *, slack_above: float, slack_left: float) -> str | None:
    """Return which side leaves the line, or ``None`` when the run fits.

    ``slack_above`` is the face's win-ascent overshoot above the baseline
    ascent. ``slack_left`` is the run's own negative side bearing. Both are
    face measurements, not a widened comparison tolerance. The outline
    bottom and the right edge still have to lie in the region.
    """
    if ink is None:
        return None
    if ink.bottom > region.bottom + TOLERANCE:
        return "bottom"
    if ink.right > region.right + TOLERANCE:
        return "right"
    if ink.y < region.y - slack_above - TOLERANCE:
        return "top"
    if ink.x < region.x - slack_left - TOLERANCE:
        return "left"
    return None
