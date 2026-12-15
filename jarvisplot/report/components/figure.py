"""Figures keep the canvas size requested by the format card."""

from __future__ import annotations

from dataclasses import dataclass

from ..boxes import Box, TOLERANCE, _text_bounds, measure_ink, text_region_escape
from ..contracts import FigureContent, FigureStyle, LocalContent
from ..diagnostics import Diagnostic, ReportFailure
from ..ops import DATA_ROLES, VIEWPORT_ROLE, ClipOp, TextOp
from .base import AbstractComponent


@dataclass(frozen=True)
class FigureComponent(AbstractComponent[FigureContent, FigureStyle]):
    def _measure(self, ctx) -> LocalContent:
        style = self.card.style
        slot = ctx.frame.column_width(ctx.span)
        requested = ctx.frame.column_width(style.span)
        if style.span != ctx.span:
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_SPAN",
                "The figure card span does not match the column it was placed in.",
                format_id=self.card.ref.format_id,
                expected=slot,
                actual=requested,
                unit="pt",
            ),))
        height = ctx.frame.figure_height(style.cells_high)
        from ..figures import figure_regions

        operations = ctx.figures.operations(self.content, requested, height, ctx.fonts)
        regions = figure_regions(self.content.kind, requested, height)
        viewport = regions[1]
        drawn = _clip_series(operations, viewport)
        _require_canvas(self, ctx, drawn, requested, height)
        if viewport.w <= 0 or viewport.h <= 0 or not _inside(
            Box(0, 0, requested, height), Box(viewport.x, viewport.y, viewport.w, viewport.h)
        ):
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_VIEWPORT", "The plot viewport must fit its canvas.",
                role="viewport", actual=vars(viewport), unit="pt",
            ),))

        return LocalContent(
            height, drawn, source=self.content.source_id,
            regions=regions,
        )


def _clip_series(operations, viewport) -> tuple[object, ...]:
    """Clip data runs in place. Decorations stay outside the viewport."""
    result: list[object] = []
    pending: list[object] = []

    def flush() -> None:
        if pending:
            result.append(ClipOp(viewport.x, viewport.y, viewport.w, viewport.h, tuple(pending), role=VIEWPORT_ROLE))
            pending.clear()

    for operation in operations:
        if getattr(operation, "role", "") in DATA_ROLES:
            pending.append(operation)
        else:
            flush()
            result.append(operation)
    flush()
    return tuple(result)


def _require_canvas(component, ctx, operations, width: float, height: float) -> None:
    primitives, _visible, error = measure_ink(operations, ctx.fonts)
    if error:
        raise ReportFailure((Diagnostic(
            error,
            "The figure contains an operation with no measurable bounds.",
            format_id=component.card.ref.format_id,
            role="figure",
        ),))
    canvas = Box(0.0, 0.0, width, height)
    problems: dict[tuple[str, str], Diagnostic] = {}

    def keep(diagnostic: Diagnostic) -> None:
        key = (diagnostic.role or "", diagnostic.pointer or "")
        current = problems.get(key)
        if current is None or _required(diagnostic) > _required(current):
            problems[key] = diagnostic

    for operation in _iter_text(operations):
        ink = _text_bounds(operation, ctx.fonts)
        if not isinstance(ink, Box):
            continue
        side = text_region_escape(
            ink,
            canvas,
            slack_above=ctx.fonts.ascent_slack(operation.font, operation.size, registered=operation.registered),
            slack_left=ctx.fonts.side_bearing(operation.font, operation.size, operation.text, registered=operation.registered),
        )
        if side is None:
            continue
        keep(_overflow(component, operation.role, ink, width, height))
    for primitive in primitives:
        if primitive.data or primitive.role in {"label", "legend", "cell", "heading", "paragraph", "caption", "formula"}:
            if not primitive.data:
                continue
            # A viewport may hide the part of a series that leaves the canvas.
            # Zero opacity does not. Concealed marks are checked at their raw bounds.
            ink = primitive.raw if primitive.concealed else primitive.visible
            if ink is None or _inside(canvas, ink):
                continue
            role = primitive.role
        else:
            ink = primitive.raw
            if ink is None or _inside(canvas, ink):
                continue
            role = primitive.role
        keep(_overflow(component, role, ink, width, height))
    if problems:
        ordered = sorted(problems.values(), key=lambda item: (item.role or "", item.code, item.pointer or "", item.message))
        raise ReportFailure(tuple(ordered))


def _iter_text(operations):
    for operation in operations:
        if isinstance(operation, TextOp):
            yield operation
        elif isinstance(operation, ClipOp):
            yield from _iter_text(operation.operations)


def _overflow(component, role: str, ink: Box, width: float, height: float) -> Diagnostic:
    required_h = ink.bottom - min(0.0, ink.y)
    required_w = ink.right - min(0.0, ink.x)
    vertical = ink.y < -TOLERANCE or ink.bottom > height + TOLERANCE
    return Diagnostic(
        "REPORT_INK_OVERFLOW",
        f"The {role} does not fit the {width:.3f} by {height:.3f} pt canvas.",
        format_id=component.card.ref.format_id,
        source=component.card.ref.origin,
        pointer="/style/cells_high" if vertical else "/style/span",
        card_pointer="/style/cells_high" if vertical else "/style/span",
        role=role,
        scope="body",
        sheet=1,
        expected={"max_width_pt": width, "max_height_pt": height},
        actual={
            "x_pt": ink.x,
            "y_pt": ink.y,
            "width_pt": ink.w,
            "height_pt": ink.h,
            "min_width_pt": required_w,
            "min_height_pt": required_h,
        },
        unit="pt",
    )


def _required(diagnostic: Diagnostic) -> tuple[float, float]:
    actual = diagnostic.actual or {}
    return (float(actual.get("min_height_pt", 0.0)), float(actual.get("min_width_pt", 0.0)))


def _inside(canvas: Box, ink: Box) -> bool:
    return (
        ink.x >= canvas.x - TOLERANCE
        and ink.y >= canvas.y - TOLERANCE
        and ink.right <= canvas.right + TOLERANCE
        and ink.bottom <= canvas.bottom + TOLERANCE
    )
