"""Parse validated card objects into immutable style records."""

from __future__ import annotations

from typing import Any

from .contracts import (
    BandChildSpec,
    BandStyle,
    BoxGuide,
    ColumnStyle,
    DimensionFace,
    DividerStyle,
    EdgeRulerStyle,
    FieldFace,
    FigureStyle,
    GridStyle,
    HeightRulerStyle,
    LaneStyle,
    LegendStyle,
    MarkOverride,
    PageFieldStyle,
    PageIconStyle,
    PageTextStyle,
    RuleStyle,
    RulerFace,
    StrokeStyle,
    TableStyle,
    TextStyle,
)
from .diagnostics import Diagnostic, ReportFailure


def _num(value: Any) -> float:
    return float(value)


def _pair(value: Any) -> tuple[float, float]:
    return (_num(value[0]), _num(value[1]))


def _items(data: dict[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    if not data:
        return ()
    return tuple((key, data[key]) for key in data)


def parse_text_style(raw: dict[str, Any]) -> TextStyle:
    style = raw["style"]
    return TextStyle(style["font"], style["color"], _num(style["size"]),
                     _num(style["line_height"]), _num(style["right_inset"]),
                     _pair(style.get("offset", (0, 0))))


def parse_divider_style(raw: dict[str, Any]) -> DividerStyle:
    style = raw["style"]
    return DividerStyle(_num(style["height"]), _num(style["stroke"]), style["color"])


def parse_table_style(raw: dict[str, Any], *, source: str | None = None) -> TableStyle:
    style = raw["style"]
    parsed = TableStyle(
        font=style["font"],
        color=style["color"],
        size=_num(style["size"]),
        line_height=_num(style["line_height"]),
        header_font=style["header_font"],
        header_color=style["header_color"],
        columns=tuple(int(item) for item in style["columns"]),
        header_rule=RuleStyle(style["header_rule"]["color"], _num(style["header_rule"]["stroke"])),
        body_rule=RuleStyle(style["body_rule"]["color"], _num(style["body_rule"]["stroke"])),
        rule_inset=_num(style["rule_inset"]),
    )
    if parsed.rule_inset >= parsed.line_height:
        raise ReportFailure((Diagnostic(
            "REPORT_RULE_INSET",
            "A table rule inset must be smaller than the row height.",
            source=source,
            format_id=raw.get("type"),
            pointer="/style/rule_inset",
            expected=f"< {parsed.line_height}",
            actual=parsed.rule_inset,
            unit="pt",
        ),))
    return parsed


def parse_figure_style(raw: dict[str, Any]) -> FigureStyle:
    style = raw["style"]
    return FigureStyle(int(style["span"]), int(style["cells_high"]))


def parse_column_style(raw: dict[str, Any]) -> ColumnStyle:
    return ColumnStyle(tuple(int(item) for item in raw["style"]["spans"]))


def parse_page_style(raw: dict[str, Any]) -> Any:
    kind = raw["type"]
    style = raw["style"]
    if kind == "page_text":
        offset = _pair(style["offset"]) if "offset" in style else (0.0, 0.0)
        return PageTextStyle(style["font"], _num(style["size"]), style["color"], offset)
    if kind == "page_icon":
        return PageIconStyle(_num(style["width"]), _num(style["height"]), style["source"])
    if kind == "page_field":
        return PageFieldStyle(
            _face(style["label"]),
            _face(style["value"]),
            _pair(style["label_offset"]),
            _pair(style["value_offset"]),
        )
    if kind in {"page_header", "page_footer"}:
        children = tuple(
            BandChildSpec(
                cid=item["cid"],
                format_id=item["format"],
                column=int(item["column"]),
                dx=_num(item["dx"]),
                dy=_num(item["dy"]),
                visible=bool(item["visible"]),
                text=item.get("text"),
                field=item.get("field"),
                label=item.get("label"),
                value=item.get("value"),
            )
            for item in style["children"]
        )
        return BandStyle(_num(style["offset"]), children)
    if kind in {"column_ruler", "row_ruler"}:
        return EdgeRulerStyle(
            digits=int(style["digits"]),
            side_offsets=tuple((key, _num(style["side_offsets"][key])) for key in style["side_offsets"]),
            index=_ruler_face(style["index"]),
            reading=_ruler_face(style["reading"]),
            dimension=_dimension(style["dimension"]),
            marks=tuple(
                (key, MarkOverride(
                    visible=style["marks"][key].get("visible"),
                    index=_items(style["marks"][key].get("index")),
                    reading=_items(style["marks"][key].get("reading")),
                    dimension=_items(style["marks"][key].get("dimension")),
                ))
                for key in style["marks"]
            ),
        )
    if kind == "height_ruler":
        return _height(style)
    if kind == "page_grid":
        return GridStyle(
            fill=style["fill"],
            fine=_stroke(style["fine"]),
            module=_stroke(style["module"]),
            frame=_stroke(style["frame"]),
            guide=_stroke(style["guide"]),
            boundary=_stroke(style["boundary"]),
            wash=_num(style["wash"]),
        )
    raise ReportFailure((Diagnostic(
        "REPORT_UNKNOWN_TYPE",
        f"Unknown page format type {kind!r}.",
        actual=kind,
    ),))


def _face(data: dict[str, Any]) -> FieldFace:
    return FieldFace(data["font"], _num(data["size"]), data["color"], bool(data.get("visible", True)))


def _ruler_face(data: dict[str, Any]) -> RulerFace:
    return RulerFace(
        data["font"], _num(data["size"]), data["color"], _pair(data["offset"]), bool(data["visible"]), data.get("text"),
    )


def _dimension(data: dict[str, Any]) -> DimensionFace:
    cap = data.get("cap_pt")
    return DimensionFace(data["color"], _num(data["stroke"]), _num(data["offset"]), bool(data["visible"]), None if cap is None else _num(cap))


def _stroke(data: dict[str, Any]) -> StrokeStyle:
    return StrokeStyle(data["color"], _num(data["stroke"]))


def box_guides(data: dict[str, Any]) -> tuple[BoxGuide, ...]:
    """Paint wide strokes first, even when a card lists the layers in a different order."""
    return tuple(
        BoxGuide(layer, item["color"], _num(item["stroke"]), item["visible"],
                 tuple(map(_num, item.get("dash", ()))))
        for layer in ("allocation", "content", "ink")
        if (item := data.get(layer))
    )


def _height(style: dict[str, Any]) -> HeightRulerStyle:
    lanes = tuple(
        (name, LaneStyle(item["side"], _num(item["label"]), _num(item["tick"]), item["color"], item["caption"]))
        for name, item in style["lanes"].items()
    )
    legend = style["legend"]
    return HeightRulerStyle(
        cid_font=style["cid"]["font"],
        cid_size=_num(style["cid"]["size"]),
        cid_color=style["cid"]["color"],
        height_font=style["height"]["font"],
        height_size=_num(style["height"]["size"]),
        height_color=style["height"]["color"],
        height_offset=_pair(style["height_offset"]),
        height_text=style["height_text"],
        tick_font=style["tick_label"]["font"],
        tick_size=_num(style["tick_label"]["size"]),
        tick_color=style["tick_label"]["color"],
        tick_label_offset=_pair(style["tick_label_offset"]),
        major_stroke=_num(style["major_stroke"]),
        minor_stroke=_num(style["minor_stroke"]),
        dimension_stroke=_num(style["dimension_stroke"]),
        ticks_visible=bool(style["ticks_visible"]),
        labels_visible=bool(style["labels_visible"]),
        lanes=lanes,
        group_fill=style["group_fill"],
        group_stroke=_num(style["group_stroke"]),
        top_stroke=_num(style["top_stroke"]),
        bottom_stroke=_num(style["bottom_stroke"]),
        bottom_dash=tuple(_num(item) for item in style["bottom_dash"]),
        legend=LegendStyle(
            visible=bool(legend["visible"]),
            clearance=_num(legend["clearance"]),
            top=_num(legend["top"]),
            bottom=_num(legend["bottom"]),
            heading_font=legend["heading"]["font"],
            heading_size=_num(legend["heading"]["size"]),
            heading_color=legend["heading"]["color"],
            body_font=legend["body"]["font"],
            body_size=_num(legend["body"]["size"]),
            body_color=legend["body"]["color"],
            title=legend["title"],
            title_color=legend["title_color"],
            description=legend["description"],
            scale=legend["scale"],
        ),
        right_tick_shift=_num(style["right_tick_shift"]),
        boxes=box_guides(style.get("boxes", {})),
    )
