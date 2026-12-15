"""Read a flow-draft-2 report without rewriting the file.

Draft 2 stores paint values in the shared style file and in the renderer.
This adapter builds the same immutable records the draft-3 engine measures.
It does not invent a fallback when a draft-3 field appears in the file.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .contracts import (
    DRAFT2,
    FORMAT_SCHEMA,
    HEADING_TYPES,
    BlockIdentity,
    CardRef,
    ColumnContent,
    ColumnStyle,
    DividerContent,
    DividerStyle,
    FigureContent,
    FigureStyle,
    ResolvedCard,
    RulerSpec,
    TableContent,
    TableStyle,
    TextContent,
    TextStyle,
    RuleStyle,
    heading_level,
)
from .diagnostics import Diagnostic, ReportFailure
from .geometry import load_frame
from .jsonio import canonical_bytes, read_json, resolve_under
from .load import ReportDocument, SourceNode
from .registry import ComponentRegistry
from .resources import fixture_root

_CID = re.compile(r"^[A-Z]{1,2}[0-9]{2,3}$")
_NAMED_SPANS = {
    (6, 6): "columns",
    (4, 4, 4): "columns.triple",
    (4, 8): "columns.asymmetric",
}
_ALLOWED = {"schema", "report_id", "title", "frame", "style", "figures", "tables", "blocks"}
_MIXED = {"formats", "ruler", "sources"}


def load_draft2(path: Path, raw: dict[str, Any], registry: ComponentRegistry) -> ReportDocument:
    source = str(path)
    _reject_shape(raw, source)
    report_id = raw["report_id"]
    root = path.resolve().parent.parent
    frame_path = resolve_under(path.parent, raw["frame"], source=source, pointer="/frame", root=root)
    frame, frame_raw = load_frame(frame_path)
    styles = read_json(resolve_under(path.parent, raw["style"], source=source, pointer="/style", root=root))
    figures = read_json(resolve_under(path.parent, raw["figures"], source=source, pointer="/figures", root=root))
    tables = read_json(resolve_under(path.parent, raw["tables"], source=source, pointer="/tables", root=root))
    implicit = read_json(fixture_root() / "draft2-implicit.json")
    ruler_raw = styles.get("ruler")
    if not isinstance(ruler_raw, dict):
        raise ReportFailure((Diagnostic(
            "REPORT_RULER",
            "Draft 2 needs a ruler in its style file.",
            report_id=report_id,
            source=str(path.parent / raw["style"]),
            pointer="/ruler",
        ),))
    ruler = RulerSpec(float(ruler_raw["step"]), float(ruler_raw["major"]), float(ruler_raw["minor_length"]), float(ruler_raw["major_length"]))
    seen: set[str] = set()
    excerpts: dict[str, dict[str, Any]] = {}
    blocks = []
    tree = []
    for index, block in enumerate(raw["blocks"]):
        component, node = _block(
            block, f"/blocks/{index}", report_id, styles, figures, tables, implicit,
            registry, seen, excerpts, source, str(path.parent / raw["style"]),
        )
        blocks.append(component)
        tree.append(node)
    return ReportDocument(
        schema=DRAFT2,
        report_id=report_id,
        title=raw["title"],
        source=source,
        frame=frame,
        frame_raw=frame_raw,
        ruler=ruler,
        blocks=tuple(blocks),
        tree=tuple(tree),
        sources=figures,
        excerpts=excerpts,
    )


def _reject_shape(raw: dict[str, Any], source: str) -> None:
    if raw.get("schema") != DRAFT2:
        raise ReportFailure((Diagnostic(
            "REPORT_UNSUPPORTED_SCHEMA",
            "Expected a flow-draft-2 report.",
            source=source,
            pointer="/schema",
            expected=DRAFT2,
            actual=raw.get("schema"),
        ),))
    for key in _MIXED:
        if key in raw:
            raise ReportFailure((Diagnostic(
                "REPORT_MIXED_CONTRACT",
                f"Draft 2 cannot contain {key!r}.",
                source=source,
                pointer=f"/{key}",
                actual=key,
            ),))
    unknown = set(raw) - _ALLOWED
    if unknown:
        name = sorted(unknown)[0]
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Unknown draft-2 field {name!r}.",
            source=source,
            pointer=f"/{name}",
            actual=name,
        ),))
    for key in ("report_id", "title", "frame", "style", "figures", "tables", "blocks"):
        if key not in raw:
            raise ReportFailure((Diagnostic(
                "REPORT_SCHEMA",
                f"Draft 2 report is missing {key!r}.",
                source=source,
                pointer=f"/{key}",
                expected=key,
            ),))


def _block(raw, pointer, report_id, styles, figures, tables, implicit, registry, seen, excerpts, source, style_origin):
    cid = raw.get("cid")
    kind = raw.get("type")
    if not isinstance(cid, str) or not _CID.fullmatch(cid) or len(cid) > 4:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD", "Invalid component id.", report_id=report_id, source=source,
            pointer=f"{pointer}/cid", actual=cid,
        ),))
    if cid in seen:
        raise ReportFailure((Diagnostic(
            "REPORT_DUPLICATE_CID", f"Duplicate component id {cid}.", report_id=report_id, cid=cid,
            source=source, pointer=f"{pointer}/cid", actual=cid,
        ),))
    seen.add(cid)
    if "at" in raw:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD", f"{cid} cannot use a fixed position.", report_id=report_id, cid=cid,
            source=source, pointer=f"{pointer}/at",
        ),))
    registration = registry.require(kind)
    if registration.placement != "flow":
        raise ReportFailure((Diagnostic(
            "REPORT_UNKNOWN_TYPE", f"{kind!r} is not a flow component.", report_id=report_id, cid=cid,
            source=source, pointer=f"{pointer}/type", actual=kind,
        ),))
    identity = BlockIdentity(report_id, cid, kind, pointer)
    if kind == "columns":
        groups = []
        nodes = []
        spans = []
        for index, child in enumerate(raw["children"]):
            span = child.get("span")
            if type(span) is not int or span < 1:
                raise ReportFailure((Diagnostic(
                    "REPORT_COLUMN_SPAN", f"{cid} has an invalid child span.", report_id=report_id, cid=cid,
                    source=source, pointer=f"{pointer}/children/{index}/span", actual=span, unit="column",
                ),))
            spans.append(span)
            built = []
            child_nodes = []
            for block_index, block in enumerate(child["blocks"]):
                component, node = _block(
                    block, f"{pointer}/children/{index}/blocks/{block_index}", report_id, styles, figures,
                    tables, implicit, registry, seen, excerpts, source, style_origin,
                )
                built.append(component)
                child_nodes.append(node)
            groups.append(tuple(built))
            nodes.append(tuple(child_nodes))
        span_key = tuple(spans)
        format_id = _NAMED_SPANS.get(span_key, "columns." + "-".join(str(item) for item in span_key))
        card = _resolved(format_id, kind, ColumnStyle(span_key), style_origin, {"spans": list(span_key)})
        node = SourceNode(cid, kind, spans=span_key, children=tuple(nodes), format_id=format_id)
        excerpts[cid] = {"format": {"type": kind, "style": {"spans": list(span_key)}}, "content": {"cid": cid, "type": kind}, "origin": style_origin}
        return registration.component(identity, ColumnContent(tuple(groups)), card), node
    if kind == "figure":
        source_id = raw.get("source")
        spec = figures.get(source_id) if isinstance(figures, dict) else None
        if not isinstance(spec, dict):
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_SOURCE", f"{cid} references unknown figure source {source_id!r}.",
                report_id=report_id, cid=cid, source=source, pointer=f"{pointer}/source", actual=source_id,
            ),))
        cells = spec.get("cells_high")
        span = spec.get("span")
        correlation = spec.get("r")
        if spec.get("kind") not in {"scan", "contours"} or type(span) is not int or type(cells) is not int or cells < 1 or not isinstance(correlation, (int, float)) or isinstance(correlation, bool) or abs(float(correlation)) >= 1:
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_SOURCE", f"{cid} has an invalid figure source.", report_id=report_id, cid=cid,
                source=source, pointer=f"{pointer}/source", actual=source_id,
            ),))
        format_id = "figure.contour" if spec["kind"] == "contours" else "figure"
        card = _resolved(format_id, kind, FigureStyle(span, cells), style_origin, spec)
        content = FigureContent(source_id, spec["kind"], float(correlation))
        node = SourceNode(cid, kind, source=source_id, format_id=format_id)
        excerpts[cid] = {"format": {"type": kind, "style": {"span": span, "cells_high": cells}}, "content": {"cid": cid, "type": kind, "source": source_id}, "source": spec, "origin": style_origin}
        return registration.component(identity, content, card), node
    if kind == "table":
        card_name = raw.get("card")
        spec = tables.get(card_name) if isinstance(tables, dict) else None
        if not isinstance(spec, dict) or spec.get("type") != "table":
            raise ReportFailure((Diagnostic(
                "REPORT_FORMAT_TYPE", f"{cid} has an incompatible table card.", report_id=report_id, cid=cid,
                source=source, pointer=f"{pointer}/card", expected="table", actual=None if spec is None else spec.get("type"),
            ),))
        paint = styles["table"]
        extra = implicit["table"]
        style = TableStyle(
            paint["font"], paint["color"], float(paint["size"]), float(paint["line_height"]),
            extra["header_font"], extra["header_color"], tuple(spec["columns"]),
            RuleStyle(extra["header_rule"]["color"], float(extra["header_rule"]["stroke"])),
            RuleStyle(extra["body_rule"]["color"], float(extra["body_rule"]["stroke"])),
            float(extra["rule_inset"]),
        )
        if style.rule_inset >= style.line_height:
            raise ReportFailure((Diagnostic(
                "REPORT_RULE_INSET", "A table rule inset must be smaller than the row height.",
                report_id=report_id, cid=cid, unit="pt", actual=style.rule_inset, expected=style.line_height,
            ),))
        content = TableContent(tuple(spec["header"]), tuple(tuple(row) for row in raw["rows"]))
        card = _resolved("table", kind, style, style_origin, {"card": card_name, "columns": spec["columns"]})
        node = SourceNode(cid, kind, header=content.header, rows=content.rows, format_id="table")
        excerpts[cid] = {"format": {"type": "table", "style": paint, "card": spec}, "content": {"cid": cid, "type": kind, "rows": raw["rows"], "header": spec["header"]}, "origin": style_origin}
        return registration.component(identity, content, card), node
    if kind == "divider":
        paint = styles["divider"]
        extra = implicit["divider"]
        style = DividerStyle(float(paint["height"]), float(extra["stroke"]), extra["color"])
        card = _resolved("divider", kind, style, style_origin, {"height": style.height, "stroke": style.stroke, "color": style.color})
        excerpts[cid] = {"format": {"type": kind, "style": {"height": style.height, "stroke": style.stroke, "color": style.color}}, "content": {"cid": cid, "type": kind}, "origin": style_origin}
        return registration.component(identity, DividerContent(), card), SourceNode(cid, kind, format_id="divider")
    if kind not in styles:
        raise ReportFailure((Diagnostic(
            "REPORT_MISSING_FORMAT", f"Draft 2 style has no {kind!r} entry.", report_id=report_id, cid=cid,
            source=style_origin, pointer=f"/{kind}", actual=kind,
        ),))
    paint = styles[kind]
    inset = float(paint.get("right_inset", implicit["text_right_inset"]))
    style = TextStyle(paint["font"], paint["color"], float(paint["size"]), float(paint["line_height"]), inset)
    card = _resolved(kind, kind, style, style_origin, {"font": style.font, "color": style.color, "size": style.size, "line_height": style.line_height, "right_inset": inset})
    level = heading_level(kind) if kind in HEADING_TYPES else None
    excerpts[cid] = {"format": {"type": kind, "style": paint}, "content": {"cid": cid, "type": kind, "text": raw["text"]}, "origin": style_origin}
    return registration.component(identity, TextContent(raw["text"], level), card), SourceNode(cid, kind, text=raw["text"], format_id=kind)


def _resolved(format_id: str, kind: str, style: Any, origin: str, payload: dict[str, Any]) -> ResolvedCard:
    digest = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    return ResolvedCard(CardRef(format_id, FORMAT_SCHEMA, origin, digest), kind, style)
