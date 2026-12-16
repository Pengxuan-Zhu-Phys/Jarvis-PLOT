"""Column, row, height and grid guides.

These operations are a separate layer. They read the body plan and never
change its coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..contracts import (
    BlockIdentity,
    EdgeRulerStyle,
    GridStyle,
    HeightRulerStyle,
    LocalContent,
    PageOccurrence,
)
from ..diagnostics import Diagnostic, ReportFailure
from ..ops import ClipOp, LineOp, RectOp
from ..page_env import LeafContent, PageDraw, PageEnv, address, bind, place_text
from .base import AbstractComponent


def _refuse(identity: BlockIdentity) -> LocalContent:
    raise ReportFailure((Diagnostic(
        "REPORT_INVALID_FIELD",
        f"{identity.cid} is a design guide and cannot join the body flow.",
        report_id=identity.report_id,
        cid=identity.cid,
    ),))


def _dimension_box(x: float, y: float, length: float, vertical: bool, stroke: float, cap: float) -> tuple[float, float, float, float]:
    """Axis-aligned bounds of a CAD dimension bar, including its end caps."""
    half = cap / 2
    pad = max(stroke, 0.0) / 2
    if vertical:
        return (x - half - pad, y - pad, cap + stroke, length + stroke)
    return (x - pad, y - half - pad, length + stroke, cap + stroke)


def _bars(x: float, y: float, length: float, vertical: bool, color: str, stroke: float, cap: float) -> tuple[LineOp, ...]:
    half = cap / 2
    if vertical:
        return (
            LineOp(x, y, x, y + length, color, stroke),
            LineOp(x - half, y, x + half, y, color, stroke),
            LineOp(x - half, y + length, x + half, y + length, color, stroke),
        )
    return (
        LineOp(x, y, x + length, y, color, stroke),
        LineOp(x, y - half, x, y + half, color, stroke),
        LineOp(x + length, y - half, x + length, y + half, color, stroke),
    )


def _merge(base: Any, override: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    data = {
        "font": getattr(base, "font", None),
        "size": getattr(base, "size", None),
        "color": getattr(base, "color", None),
        "offset": getattr(base, "offset", 0),
        "visible": getattr(base, "visible", True),
        "text": getattr(base, "text", None),
        "stroke": getattr(base, "stroke", None),
        "cap_pt": getattr(base, "cap_pt", None),
    }
    for key, value in override:
        data[key] = value
    return data


@dataclass(frozen=True)
class EdgeRulerComponent(AbstractComponent[LeafContent, EdgeRulerStyle]):
    vertical = False

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse(self.identity)

    def compose(self, env: PageEnv) -> PageDraw:
        style = self.card.style
        frame = env.frame
        vertical = self.vertical
        count = frame.rows if vertical else frame.columns
        length = frame.module_h if vertical else frame.module_w
        pitch = frame.pitch_y if vertical else frame.pitch_x
        prefix = frame.row_prefix if vertical else frame.column_prefix
        sides = frame.row_sides if vertical else frame.column_sides
        offsets = dict(style.side_offsets)
        marks = dict(style.marks)
        allowed = {str(index + 1) for index in range(count)}
        for key in marks:
            if key not in allowed:
                raise ReportFailure((Diagnostic(
                    "REPORT_RULER",
                    f"{self.identity.cid} has no mark {key}.",
                    cid=self.identity.cid,
                    format_id=self.card.ref.format_id,
                    source=self.card.ref.origin,
                    actual=key,
                ),))
        operations: list[Any] = []
        boxes: list[tuple[str, float, float, float, float]] = []
        occurrences = [PageOccurrence(
            env.sheet, self.identity.cid, self.identity.type, self.card.ref.format_id,
            address(env.sheet, self.identity.cid), 0.0, 0.0, frame.content_w, env.content_h, True,
        )]
        for side in sides:
            if side not in offsets:
                raise ReportFailure((Diagnostic(
                    "REPORT_RULER",
                    f"{self.identity.cid} is missing the {side} offset.",
                    cid=self.identity.cid,
                    source=self.card.ref.origin,
                    expected=side,
                ),))
            edge = offsets[side]
            if side == "bottom":
                edge += env.content_h
            if side == "right":
                edge += frame.content_w
            for index in range(count):
                key = str(index + 1)
                override = marks.get(key)
                if override is not None and override.visible is False:
                    continue
                x, y = (edge, index * pitch) if vertical else (index * pitch, edge)
                before = len(boxes)
                start = len(operations)
                for field, base, pairs in (
                    ("index", style.index, () if override is None else override.index),
                    ("reading", style.reading, () if override is None else override.reading),
                    ("dimension", style.dimension, () if override is None else override.dimension),
                ):
                    face = _merge(base, pairs)
                    if not face["visible"]:
                        continue
                    owner = f"{self.identity.cid} / {side} / {index + 1} / {field}"
                    path = f"/style/{field}/offset"
                    if "offset" in dict(pairs):
                        path = f"/style/marks/{key}/{field}/offset"
                    if field == "dimension":
                        shift = float(face["offset"])
                        cap = env.cap if face["cap_pt"] is None else float(face["cap_pt"])
                        dx = x + shift if vertical else x
                        dy = y if vertical else y + shift
                        stroke = float(face["stroke"])
                        operations.extend(replace(op, role="dimension", card_pointer=path) for op in
                                          _bars(dx, dy, length, vertical, face["color"], stroke, cap))
                        boxes.append((owner, *_dimension_box(dx, dy, length, vertical, stroke, cap)))
                    else:
                        if field == "index":
                            caption = prefix + key.zfill(style.digits)
                        else:
                            caption = bind(face["text"] or "", {"length": length}, cid=self.identity.cid, source=self.card.ref.origin)
                        drawn, box = place_text(
                            env, x, y, caption, face["font"], float(face["size"]), face["color"],
                            tuple(face["offset"]), cid=self.identity.cid,
                        )
                        operations.extend(replace(op, role=field, card_pointer=path) for op in drawn)
                        boxes.append((owner, *box))
                owned = boxes[before:]
                if owned:
                    x0 = min(item[1] for item in owned)
                    y0 = min(item[2] for item in owned)
                    x1 = max(item[1] + item[3] for item in owned)
                    y1 = max(item[2] + item[4] for item in owned)
                    mark = (x0, y0, x1 - x0, y1 - y0)
                else:
                    mark = (x, y, length, 0.0)
                occurrences.append(PageOccurrence(
                    env.sheet, self.identity.cid, self.identity.type, self.card.ref.format_id,
                    address(env.sheet, self.identity.cid, side, index + 1),
                    *mark, True, parent_id=occurrences[0].address, role="mark",
                    operations=tuple(operations[start:]),
                ))
        return PageDraw(tuple(operations), tuple(boxes), tuple(occurrences))


@dataclass(frozen=True)
class ColumnRulerComponent(EdgeRulerComponent):
    kind = "column_ruler"
    placement = "guide"
    vertical = False


@dataclass(frozen=True)
class RowRulerComponent(EdgeRulerComponent):
    kind = "row_ruler"
    placement = "guide"
    vertical = True


@dataclass(frozen=True)
class HeightRulerComponent(AbstractComponent[LeafContent, HeightRulerStyle]):
    kind = "height_ruler"
    placement = "guide"

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse(self.identity)

    def compose(self, env: PageEnv, placed: tuple[Any, ...]) -> PageDraw:
        style = self.card.style
        lanes = style.lanes
        names = [name for name, _lane in lanes]
        busy: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
        chosen: list[tuple[Any, str, Any]] = []
        for block in placed:
            group = block.type == "columns"
            preferred = "group" if group else block.lane
            y = block.y
            height = block.h

            def open_track(name: str, top: float = y, bottom: float = y + height) -> bool:
                return all(top >= end - 1e-6 or bottom <= start + 1e-6 for start, end in busy[name])

            order = [preferred, *names]
            lane = next((name for name in order if name in busy and open_track(name)), None)
            if lane is None:
                raise ReportFailure((Diagnostic(
                    "REPORT_GUIDE_TRACK",
                    f"{block.cid} needs {len(names) + 1} height-ruler tracks; {len(names)} are available.",
                    report_id=block.measured.identity.report_id,
                    cid=block.cid,
                    expected={"available_tracks": len(names), "lanes": names},
                    actual={"required_tracks": len(names) + 1, "available_tracks": len(names), "lane": block.lane},
                ),))
            busy[lane].append((y, y + height))
            chosen.append((block, lane, dict(lanes)[lane]))
        operations: list[Any] = []
        labels = []

        def label_text(x, y, value, font, size, color):
            return place_text(env, x, y, value, font, size, color, (0.0, 0.0), cid=self.identity.cid)

        def label_mark(owner, drawn, box, path="/style/legend/top"):
            drawn = tuple(replace(op, card_pointer=path) for op in drawn)
            parts = owner.split(" / ")[1:]
            labels.append(PageOccurrence(
                env.sheet, self.identity.cid, self.identity.type, self.card.ref.format_id,
                address(env.sheet, self.identity.cid, *parts), *box, True,
                parent_id=address(env.sheet, self.identity.cid), role=parts[-1],
                operations=tuple(drawn),
            ))
            operations.extend(drawn)
        frame = env.frame
        for block, lane, track in chosen:
            tick_path = f"/style/lanes/{lane}/tick"
            y = block.y
            height = block.h
            base = 0.0 if track.side == "left" else frame.content_w
            label = base + track.label
            tick = base + track.tick
            color = track.color
            operations.extend(replace(op, role="dimension", card_pointer=tick_path) for op in
                              _bars(tick, y, height, True, color, style.dimension_stroke, env.cap))
            cid_color = color if style.cid_color == "lane" else style.cid_color
            drawn, box = label_text(label, y, block.cid, style.cid_font, style.cid_size, cid_color)
            label_mark(f"{self.identity.cid} / {block.cid} / cid", drawn, box, f"/style/lanes/{lane}/label")
            hx, hy = style.height_offset
            height_label = bind(style.height_text, {"height": _plain_height(height)}, cid=block.cid)
            drawn, box = label_text(label + hx, y + hy, height_label, style.height_font, style.height_size, style.height_color)
            label_mark(f"{self.identity.cid} / {block.cid} / height", drawn, box, "/style/height_offset")
            direction = 1 if label > tick else -1
            if style.ticks_visible:
                step = int(env.frame.cell)
                major = int(round(step * 5))
                for dist in range(step, int(round(height)), step):
                    is_major = dist % major == 0
                    stroke = style.major_stroke if is_major else style.minor_stroke
                    length = env.values["major_length"] if is_major else env.values["minor_length"]
                    operations.append(LineOp(tick, y + dist, tick + direction * length, y + dist, color, stroke, role="tick", card_pointer=tick_path))
                    if is_major and style.labels_visible:
                        tx, ty = style.tick_label_offset
                        shift = style.right_tick_shift if direction > 0 else 0.0
                        tick_color = color if style.tick_color == "lane" else style.tick_color
                        drawn, box = label_text(
                            label + tx + shift, y + dist + ty, str(dist),
                            style.tick_font, style.tick_size, tick_color,
                        )
                        label_mark(f"{self.identity.cid} / {block.cid} / tick / {dist}", drawn, box, "/style/tick_label_offset")
            if block.type == "columns":
                for edge in block.measured.splits:
                    operations.append(RectOp(edge, y, frame.gutter, height, fill=style.group_fill))
                if not style.boxes:
                    operations.append(LineOp(block.x, y + height, block.x + block.w, y + height, color, style.group_stroke))
            elif not style.boxes:
                operations.append(LineOp(block.x, y, block.x + block.w, y, color, style.top_stroke))
                operations.append(LineOp(block.x, y + height, block.x + block.w, y + height, color, style.bottom_stroke, style.bottom_dash))
        if style.boxes:
            from ..render.guides import component_outlines

            operations.extend(component_outlines(style.boxes, env, placed))
        legend = style.legend
        if placed and legend.visible and env.content_h - max(block.y + block.h for block in placed) > legend.clearance:
            heading_color = legend.heading_color
            for index, (lane_name, track) in enumerate(lanes):
                color = track.color if heading_color == "lane" else heading_color
                drawn, box = label_text(
                    index * 2 * frame.pitch_x, env.content_h + legend.top, track.caption,
                    legend.heading_font, legend.heading_size, color,
                )
                label_mark(f"{self.identity.cid} / legend / {lane_name}", drawn, box)
            origin = 8 * frame.pitch_x
            title_color = legend.title_color
            drawn, box = label_text(
                origin, env.content_h + legend.top, legend.title,
                legend.heading_font, legend.heading_size, title_color,
            )
            label_mark(f"{self.identity.cid} / legend / title", drawn, box)
            scale = bind(legend.scale, {
                "step": env.values.get("step", frame.cell),
                "major": env.values.get("major", frame.cell * 5),
                "gutter": frame.gutter,
                "minor_length": env.values.get("minor_length"),
                "major_length": env.values.get("major_length"),
            }, cid=self.identity.cid)
            drawn, box = label_text(
                origin, env.content_h + legend.bottom, scale,
                legend.body_font, legend.body_size, legend.body_color,
            )
            label_mark(f"{self.identity.cid} / legend / scale", drawn, box, "/style/legend/bottom")
            if style.boxes:
                for index, guide in enumerate(style.boxes):
                    if guide.visible:
                        drawn, box = label_text(
                            index * 2 * frame.pitch_x, env.content_h + legend.bottom,
                            guide.layer.upper(), legend.body_font, legend.body_size, guide.color,
                        )
                        label_mark(f"{self.identity.cid} / legend / {guide.layer}", drawn, box,
                                   f"/style/boxes/{guide.layer}/color")
            else:
                drawn, box = label_text(
                    0, env.content_h + legend.bottom, legend.description,
                    legend.body_font, legend.body_size, legend.body_color,
                )
                label_mark(f"{self.identity.cid} / legend / description", drawn, box, "/style/legend/bottom")
        occurrence = PageOccurrence(
            env.sheet, self.identity.cid, self.identity.type, self.card.ref.format_id,
            address(env.sheet, self.identity.cid), 0.0, 0.0, frame.content_w, env.content_h, True,
        )
        return PageDraw(tuple(operations), (), (occurrence, *labels))


@dataclass(frozen=True)
class GridComponent(AbstractComponent[LeafContent, GridStyle]):
    kind = "page_grid"
    placement = "guide"

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse(self.identity)

    def compose(self, env: PageEnv, regions: tuple[tuple[float, float, float, float], ...]) -> PageDraw:
        style = self.card.style
        frame = env.frame
        operations: list[Any] = []
        for left, top, width, height in regions:
            local: list[Any] = []
            module_w = int(frame.module_w)
            module_h = int(frame.module_h)
            pitch_x = int(frame.pitch_x)
            pitch_y = int(frame.pitch_y)
            cell = int(frame.cell)
            for origin_y in range(0, int(round(height)), pitch_y):
                for origin_x in range(0, int(round(width)), pitch_x):
                    local.append(RectOp(origin_x, origin_y, module_w, module_h, fill=style.fill))
                    for step in range(cell, module_w, cell):
                        local.append(LineOp(origin_x + step, origin_y, origin_x + step, origin_y + module_h, style.fine.color, style.fine.stroke))
                    for step in range(cell, module_h, cell):
                        local.append(LineOp(origin_x, origin_y + step, origin_x + module_w, origin_y + step, style.fine.color, style.fine.stroke))
                    if not env.full_frame:
                        local.append(RectOp(origin_x, origin_y, module_w, module_h, stroke=style.module.color, stroke_width=style.module.stroke))
            operations.append(ClipOp(left, top, width, height, tuple(_shift(item, left, top) for item in local)))
        columns = _module_edges(frame.columns, frame.pitch_x, frame.module_w)
        rows = _module_edges(frame.rows, frame.pitch_y, frame.module_h) if env.full_frame else ()
        for x in columns:
            operations.append(LineOp(x, -frame.margin_y, x, env.content_h + frame.margin_y, style.guide.color, style.guide.stroke))
        for y in rows:
            operations.append(LineOp(-frame.margin_x, y, frame.content_w + frame.margin_x, y, style.guide.color, style.guide.stroke))
        if env.full_frame:
            for x in columns:
                operations.append(LineOp(x, 0, x, env.content_h, style.frame.color, style.frame.stroke))
            for y in rows:
                operations.append(LineOp(0, y, frame.content_w, y, style.frame.color, style.frame.stroke))
        for x in (0.0, frame.content_w):
            operations.append(LineOp(x, -frame.margin_y, x, env.content_h + frame.margin_y, style.boundary.color, style.boundary.stroke))
        for y in (0.0, env.content_h):
            operations.append(LineOp(-frame.margin_x, y, frame.content_w + frame.margin_x, y, style.boundary.color, style.boundary.stroke))
        occurrence = PageOccurrence(
            env.sheet, self.identity.cid, self.identity.type, self.card.ref.format_id,
            address(env.sheet, self.identity.cid), 0.0, 0.0, frame.content_w, env.content_h, True,
        )
        return PageDraw(tuple(operations), (), (occurrence,))


def _module_edges(count: int, pitch: float, module: float) -> tuple[float, ...]:
    edges = [index * pitch + edge for index in range(count) for edge in (0.0, module)]
    return tuple(edges[1:-1])


def _shift(operation: Any, dx: float, dy: float) -> Any:
    if isinstance(operation, RectOp):
        return RectOp(operation.x + dx, operation.y + dy, operation.w, operation.h, operation.fill, operation.stroke, operation.stroke_width, operation.dash)
    if isinstance(operation, LineOp):
        return LineOp(operation.x0 + dx, operation.y0 + dy, operation.x1 + dx, operation.y1 + dy, operation.color, operation.stroke, operation.dash)
    return operation


def _plain_height(value: float) -> int | float:
    if float(value).is_integer():
        return int(value)
    return value
