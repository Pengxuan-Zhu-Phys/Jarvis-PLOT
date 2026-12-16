"""Analytical sample figures.

The format card owns the outer canvas. This provider owns the sample
curves, axes, and legends. It does not scale a canvas to fill padding.
"""

from __future__ import annotations

import math

from .boxes import Box, overlaps, _text_bounds
from .contracts import FigureContent
from .diagnostics import Diagnostic, ReportFailure
from .ops import CircleOp, LineOp, PathOp, TextOp
from .font_alignment import load_font_alignment
from .ratio_grid import load_ratio

from .vector_source import load_pdf

CARD_LOADERS = {
    "rectRatio": load_ratio,
    "publication_pdf": load_pdf,
    "font_alignment": load_font_alignment,
}

# The scan sample reserves this chrome for the legend, the Q label and the
# x-axis caption. The plotting viewport is what remains. A non-positive
# remainder reverses the scientific axis, so it is rejected before any
# data operation is built.
_SCAN_TOP = 30.0
_SCAN_BOTTOM = 25.0
_SCAN_SIDE = 45.0

BLUE = "#2541B6"
RED = "#C73D51"
AXIS = "#394E66"
INK = "#132349"


class AnalyticalFigures:
    def operations(self, content: FigureContent, width: float, height: float, fonts) -> tuple[object, ...]:
        if content.layout is not None:
            return content.layout.operations(width, height, fonts, content.view)
        if content.kind == "scan":
            return tuple(_scan(width, height, content.r, fonts))
        if content.kind == "contours":
            return tuple(_contours(width, height, content.r, fonts))
        raise ReportFailure((Diagnostic(
            "REPORT_FIGURE_SOURCE",
            f"Unsupported figure kind {content.kind!r}.",
            actual=content.kind,
            expected=["scan", "contours", *CARD_LOADERS],
        ),))


def _label(text: str) -> str:
    return str(text).replace("-", "−")


def _text(fonts, x: float, y: float, text: str, size: float, font: str, color: str, align: float = 0.0, role: str = "label") -> list[TextOp]:
    from .textflow import text_runs

    return list(text_runs(fonts, _label(text), font, size, color, x, y, role=role, align=align)[0])


def _scan(width: float, height: float, correlation: float, fonts) -> list[object]:
    plot_w = width - _SCAN_SIDE
    plot_h = height - _SCAN_TOP - _SCAN_BOTTOM
    if plot_w <= 1e-6 or plot_h <= 1e-6:
        raise ReportFailure((Diagnostic(
            "REPORT_FIGURE_VIEWPORT",
            "The scan plotting viewport is not positive, so the vertical axis would reverse.",
            role="viewport",
            pointer="/style/cells_high",
            card_pointer="/style/cells_high",
            expected={
                "min_plot_height_pt": 0.0,
                "min_plot_width_pt": 0.0,
                "chrome_top_pt": _SCAN_TOP,
                "chrome_bottom_pt": _SCAN_BOTTOM,
            },
            actual={
                "plot_width_pt": plot_w,
                "plot_height_pt": plot_h,
                "canvas_width_pt": width,
                "canvas_height_pt": height,
            },
            unit="pt",
        ),))

    def xpos(value: float) -> float:
        return 30 + (value + 2) / 4 * plot_w

    def ypos(loss: float) -> float:
        # Loss increases upward. y grows downward, so a larger loss is a smaller y.
        return height - _SCAN_BOTTOM - plot_h * loss / 4

    ops: list[object] = []
    for tick in range(5):
        ops.append(LineOp(xpos(-2), ypos(tick), xpos(2), ypos(tick), "#D2DDEB", 0.45, role="axis"))
        ops.extend(_text(fonts, xpos(-2) - 5, ypos(tick) - 2.6, str(tick), 8, "Body", AXIS, 1, role="tick_label"))
    for tick in (-2, -1, 0, 1, 2):
        ops.append(LineOp(xpos(tick), ypos(0), xpos(tick), ypos(0) + 3, AXIS, 0.6, role="axis"))
        ops.extend(_text(fonts, xpos(tick), ypos(0) + 6, str(tick), 8, "Body", AXIS, 0.5, role="tick_label"))
    ops.append(LineOp(xpos(-2), ypos(0), xpos(2), ypos(0), AXIS, 0.6, role="axis"))
    ops.append(LineOp(xpos(-2), ypos(0), xpos(-2), ypos(4), AXIS, 0.6, role="axis"))
    ops.extend(_text(fonts, 5, 26, "Q", 9, "Title", AXIS))
    ops.extend(_text(fonts, xpos(0) - 2, height - 9, "x", 9, "Title", AXIS))
    ops.append(LineOp(xpos(-2), ypos(1), xpos(2), ypos(1), "#495E78", 0.85, (3, 2), role="axis"))
    for index, (scale, color, label) in enumerate((
        (1, BLUE, "Profiled"),
        (math.sqrt(1 - correlation * correlation), RED, "Fixed"),
    )):
        origin = 30 + 85 * index
        ops.append(LineOp(origin, 12, origin + 17, 12, color, 1.7, role="legend"))
        ops.extend(_text(fonts, origin + 21, 8, label, 8.7, "Title", color, role="legend"))
        points = tuple((xpos(scale * step / 50), ypos((step / 50) ** 2)) for step in range(-100, 101))
        ops.append(PathOp(points, color, 1.6, role="series"))
        for sign in (-1, 1):
            ops.append(CircleOp(xpos(sign * scale), ypos(1), 2.5, color, "#FFFFFF", 0.5, role="series"))
    # Loss increases upward. y grows downward, so the top tick is above the axis.
    if not ypos(4) < ypos(0) - 1e-6:
        raise ReportFailure((Diagnostic(
            "REPORT_FIGURE_VIEWPORT",
            "The scan vertical axis does not increase upward.",
            role="axis",
            pointer="/style/cells_high",
            card_pointer="/style/cells_high",
            expected={"direction": "upward"},
            actual={"y_at_loss_0": ypos(0), "y_at_loss_4": ypos(4), "plot_height_pt": plot_h},
            unit="pt",
        ),))
    _require_tick_clearance(ops, fonts, width, height, plot_h)
    return ops


def figure_regions(kind: str, width: float, height: float):
    """Outer canvas and the distinct plotting viewport, in local points.

    The scan viewport is the canvas minus its measured chrome. The contour
    viewport is the axis rectangle implied by the 15 pt data scale. Neither
    rectangle is the outer content box.
    """
    from .contracts import Region

    content = Region(0.0, 0.0, width, height, "content", "/style/cells_high")
    if kind == "scan":
        viewport = Region(
            30.0, _SCAN_TOP, width - _SCAN_SIDE, height - _SCAN_TOP - _SCAN_BOTTOM,
            "viewport", "/style/cells_high",
        )
    elif kind == "contours":
        span = 15.0 * 7.0
        cx = width / 2
        cy = height / 2 - 2
        viewport = Region(cx - 15.0 * 3.5, cy - 15.0 * 3.5, span, span, "viewport", "/style/cells_high")
    else:
        viewport = content
    return (content, viewport)


def _require_tick_clearance(ops: list[object], fonts, width: float, height: float, plot_h: float) -> None:
    """Reject tick labels whose measured outlines occupy the same space."""
    labels = [op for op in ops if isinstance(op, TextOp) and op.role == "tick_label"]
    boxes: list[tuple[TextOp, Box]] = []
    for operation in labels:
        ink = _text_bounds(operation, fonts)
        if isinstance(ink, Box):
            boxes.append((operation, ink))
    for index, (left, left_box) in enumerate(boxes):
        for right, right_box in boxes[index + 1:]:
            if not overlaps(left_box, right_box):
                continue
            label_h = max(left_box.h, right_box.h)
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_COLLISION",
                f"Tick label {left.text} overlaps tick label {right.text}.",
                role="tick",
                peer=right.text,
                pointer="/style/cells_high",
                card_pointer="/style/cells_high",
                expected={"min_plot_height_pt": label_h * 4, "min_canvas_height_pt": label_h * 4 + _SCAN_TOP + _SCAN_BOTTOM},
                actual={
                    "plot_height_pt": plot_h,
                    "canvas_width_pt": width,
                    "canvas_height_pt": height,
                    "left": {"x": left_box.x, "y": left_box.y, "w": left_box.w, "h": left_box.h},
                    "right": {"x": right_box.x, "y": right_box.y, "w": right_box.w, "h": right_box.h},
                },
                unit="pt",
            ),))


def _contours(width: float, height: float, correlation: float, fonts) -> list[object]:
    cx = width / 2
    cy = height / 2 - 2

    def xpos(value: float) -> float:
        return cx + 15 * value

    def ypos(value: float) -> float:
        return cy - 15 * value

    ops: list[object] = []
    for scale, fill, color in (
        (3, "#E7EDFD", "#617BCC"),
        (2, "#BDCDFB", "#3A51B6"),
        (1, "#788FDE", "#18247C"),
    ):
        points = []
        for step in range(241):
            angle = step * math.pi / 120
            x = scale * math.cos(angle)
            y = correlation * x + math.sqrt(1 - correlation * correlation) * scale * math.sin(angle)
            points.append((xpos(x), ypos(y)))
        ops.append(PathOp(tuple(points), color, 0.9, fill, True, role="series"))
    for tick in (-3, 0, 3):
        ops.extend(_text(fonts, xpos(tick), ypos(-3.5) + 4, str(tick), 7, "Body", AXIS, 0.5))
        ops.extend(_text(fonts, xpos(-3.5) - 4, ypos(tick) - 2.5, str(tick), 7, "Body", AXIS, 1))
        ops.append(LineOp(xpos(tick), ypos(-3.5), xpos(tick), ypos(-3.5) + 2, AXIS, 0.6, role="axis"))
        ops.append(LineOp(xpos(-3.5) - 2, ypos(tick), xpos(-3.5), ypos(tick), AXIS, 0.6, role="axis"))
    ops.append(LineOp(xpos(-3.5), ypos(-3.5), xpos(3.5), ypos(-3.5), AXIS, 0.6, role="axis"))
    ops.append(LineOp(xpos(-3.5), ypos(3.5), xpos(-3.5), ypos(-3.5), AXIS, 0.6, role="axis"))
    ops.extend(_text(fonts, xpos(3.5) + 4, ypos(-3.5) - 3, "x", 8, "Body", AXIS))
    ops.extend(_text(fonts, xpos(-3.5) - 17, ypos(3.5) - 3, "y", 8, "Body", AXIS))
    ops.append(LineOp(xpos(-3.3), ypos(-3.3 * correlation), xpos(3.3), ypos(3.3 * correlation), RED, 1.05, (3, 2), role="axis"))
    ops.append(CircleOp(cx, cy, 1.65, INK, None, 0, role="series"))
    return ops
