"""Vertical flow on the publication grid.

Every flow block is allocated a multiple of the frame cell. Column groups
share one top, keep the gutter, and take the height of the tallest column.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

from .contracts import (
    LocalChild,
    LocalContent,
    MeasuredBlock,
    PlacedBlock,
    RulerSpec,
)
from .diagnostics import Diagnostic, ReportFailure
from .geometry import Frame


@dataclass(frozen=True)
class MeasureContext:
    frame: Frame
    span: int
    width: float
    absolute_y: float
    fonts: Any
    placement: Any
    services: Any
    figures: Any
    report_id: str
    ruler: RulerSpec
    cache: dict

    def derive(self, **changes: Any) -> MeasureContext:
        return replace(self, **changes)


@dataclass(frozen=True)
class _Sequence:
    height: float
    children: tuple[LocalChild, ...]


class FlowPlacement:
    """Round a natural height up to the next cell boundary."""

    def __init__(self, quantum: float):
        self.quantum = quantum

    def allocate(self, identity, ref, width: float, local: LocalContent) -> MeasuredBlock:
        content_h = local.content_h
        if not math.isfinite(content_h) or content_h <= 0:
            raise ReportFailure((Diagnostic(
                "REPORT_INVALID_FIELD",
                f"{identity.cid} has a non-positive content height.",
                report_id=identity.report_id,
                cid=identity.cid,
                format_id=ref.format_id,
                pointer=identity.pointer,
                actual=content_h,
                unit="pt",
            ),))
        units = math.ceil(content_h / self.quantum - 1e-9)
        allocated = self.quantum * units
        pad = allocated - content_h
        return MeasuredBlock(
            identity=identity,
            card=ref,
            width=width,
            content_h=content_h,
            allocated_h=allocated,
            pad_bottom=pad,
            operations=local.operations,
            lines=local.lines,
            children=local.children,
            child_heights=local.child_heights,
            splits=local.splits,
            source=local.source,
            regions=local.regions,
        )


class FlowServices:
    def columns(self, component, ctx: MeasureContext) -> LocalContent:
        return _flow_columns(component, ctx)


def layout_blocks(blocks: Sequence[Any], ctx: MeasureContext) -> tuple[PlacedBlock, ...]:
    sequence = _measure_sequence(blocks, ctx, 0.0, "first")
    placed: list[PlacedBlock] = []
    for child in sequence.children:
        placed.extend(_place(child.measured, child.local_x, child.local_y, None, child.order, None, child.lane))
    _check_bounds(placed, ctx.frame, ctx.report_id)
    return tuple(placed)


def _measure_sequence(blocks: Sequence[Any], ctx: MeasureContext, absolute_top: float, lane: str) -> _Sequence:
    if not blocks:
        raise ReportFailure((Diagnostic(
            "REPORT_COLUMN_SPAN",
            "A column or report has no blocks.",
            report_id=ctx.report_id,
        ),))
    cursor = 0.0
    children: list[LocalChild] = []
    for index, component in enumerate(blocks):
        if index:
            cursor += ctx.frame.gutter
        here = absolute_top + cursor
        measured = component.measure(ctx.derive(absolute_y=here))
        bottom = here + measured.allocated_h
        if bottom > ctx.frame.content_h + 1e-6:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_OVERFLOW",
                f"{component.identity.cid} ends at {bottom:.3f} pt, past the content area.",
                report_id=ctx.report_id,
                cid=component.identity.cid,
                format_id=component.card.ref.format_id,
                pointer=component.identity.pointer,
                source=component.card.ref.origin,
                expected=ctx.frame.content_h,
                actual=bottom,
                unit="pt",
            ),))
        children.append(LocalChild(0.0, cursor, index, None, lane, measured))
        cursor += measured.allocated_h
    return _Sequence(cursor, tuple(children))


def _flow_columns(component, ctx: MeasureContext) -> LocalContent:
    spans = component.card.style.spans
    groups = component.content.children
    identity = component.identity
    if len(spans) != len(groups) or sum(spans) != ctx.span or any(span < 1 for span in spans):
        raise ReportFailure((Diagnostic(
            "REPORT_COLUMN_SPAN",
            f"{identity.cid} spans {list(spans)} do not fill {ctx.span} columns with one child each.",
            report_id=identity.report_id,
            cid=identity.cid,
            format_id=component.card.ref.format_id,
            pointer=identity.pointer,
            expected=ctx.span,
            actual=sum(spans) if spans else 0,
            unit="column",
        ),))
    local: list[LocalChild] = []
    heights: list[float] = []
    splits: list[float] = []
    x = 0.0
    for index, (span, group) in enumerate(zip(spans, groups)):
        if index:
            splits.append(x - ctx.frame.gutter)
        lane = "first" if index == 0 else "last" if index == len(spans) - 1 else "middle"
        width = ctx.frame.column_width(span)
        child_ctx = ctx.derive(span=span, width=width)
        sequence = _measure_sequence(group, child_ctx, ctx.absolute_y, lane)
        for item in sequence.children:
            local.append(LocalChild(item.local_x + x, item.local_y, item.order, index, lane, item.measured))
        heights.append(sequence.height)
        x += ctx.frame.pitch_x * span
    return LocalContent(
        content_h=max(heights),
        children=tuple(local),
        child_heights=tuple(heights),
        splits=tuple(splits),
    )


def _place(measured, x, y, parent, order, column_index, lane) -> list[PlacedBlock]:
    placed = [PlacedBlock(1, x, y, parent, column_index, order, lane, measured)]
    for child in measured.children:
        placed.extend(_place(
            child.measured,
            x + child.local_x,
            y + child.local_y,
            measured.identity.cid,
            child.order,
            child.column_index,
            child.lane,
        ))
    return placed


def _check_bounds(placed: Sequence[PlacedBlock], frame: Frame, report_id: str) -> None:
    for block in placed:
        right = block.x + block.w
        bottom = block.y + block.h
        if block.x < -1e-6 or block.y < -1e-6 or right > frame.content_w + 1e-6 or bottom > frame.content_h + 1e-6:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_OVERFLOW",
                f"{block.cid} falls outside the content area.",
                report_id=report_id,
                cid=block.cid,
                format_id=block.measured.card.format_id,
                pointer=block.measured.identity.pointer,
                expected=f"{frame.content_w} x {frame.content_h}",
                actual=f"{right} x {bottom}",
                unit="pt",
            ),))
        if block.h % frame.cell != 0 or not 0 <= block.measured.pad_bottom < frame.cell:
            raise ReportFailure((Diagnostic(
                "REPORT_INVALID_FIELD",
                f"{block.cid} allocation is not a multiple of {frame.cell:g} pt.",
                report_id=report_id,
                cid=block.cid,
                actual=block.h,
                unit="pt",
            ),))


def make_context(frame: Frame, fonts, figures, report_id: str, ruler: RulerSpec) -> MeasureContext:
    if ruler.step != frame.cell or ruler.major != frame.cell * 5:
        raise ReportFailure((Diagnostic(
            "REPORT_RULER",
            "The report ruler must use a 5 pt step and 25 pt major labels.",
            report_id=report_id,
            expected={"step": frame.cell, "major": frame.cell * 5},
            actual={"step": ruler.step, "major": ruler.major},
            unit="pt",
        ),))
    if ruler.minor_length >= ruler.major_length:
        raise ReportFailure((Diagnostic(
            "REPORT_RULER",
            "The minor tick must be shorter than the major tick.",
            report_id=report_id,
            expected=ruler.major_length,
            actual=ruler.minor_length,
            unit="pt",
        ),))
    return MeasureContext(
        frame=frame,
        span=frame.columns,
        width=frame.content_w,
        absolute_y=0.0,
        fonts=fonts,
        placement=FlowPlacement(frame.cell),
        services=FlowServices(),
        figures=figures,
        report_id=report_id,
        ruler=ruler,
        cache={},
    )
