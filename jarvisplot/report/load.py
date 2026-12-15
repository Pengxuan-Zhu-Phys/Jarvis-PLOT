"""Build a report document from a draft-3 file.

The factory resolves cards, checks identities and attaches column children
and figure sources. It does not measure or paint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cards import FormatCatalog, load_catalog
from .contracts import (
    DRAFT1,
    DRAFT2,
    DRAFT3,
    HEADING_TYPES,
    BlockIdentity,
    ColumnContent,
    DividerContent,
    FigureContent,
    RulerSpec,
    TableContent,
    TextContent,
    heading_level,
)
from .diagnostics import Diagnostic, ReportFailure
from .geometry import Frame, load_frame
from .jsonio import read_json, resolve_under
from .registry import ComponentRegistry, standard_registry

import re

_CID = re.compile(r"^[A-Z]{1,2}[0-9]{2,3}$")


@dataclass(frozen=True)
class SourceNode:
    cid: str
    type: str
    text: str | None = None
    header: tuple[str, ...] | None = None
    rows: tuple[tuple[str, ...], ...] | None = None
    source: str | None = None
    spans: tuple[int, ...] | None = None
    children: tuple[tuple[SourceNode, ...], ...] | None = None
    format_id: str | None = None


@dataclass(frozen=True)
class ReportDocument:
    schema: str
    report_id: str
    title: str
    source: str
    frame: Frame
    frame_raw: dict[str, Any]
    ruler: RulerSpec
    blocks: tuple[Any, ...]
    tree: tuple[SourceNode, ...]
    sources: dict[str, dict[str, Any]]
    excerpts: dict[str, dict[str, Any]] = field(default_factory=dict)
    font_card: str | None = None


def load_report(path: Path, registry: ComponentRegistry | None = None) -> ReportDocument:
    """Read a flow report. Draft 2 uses its adapter. Draft 3 uses format cards."""
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ReportFailure((Diagnostic("REPORT_SCHEMA", "A report must be a JSON object.", source=str(path)),))
    schema = raw.get("schema")
    if schema == DRAFT3:
        return _load_draft3(path, raw, registry or standard_registry())
    if schema == DRAFT2:
        from .draft2 import load_draft2

        return load_draft2(path, raw, registry or standard_registry())
    if schema == DRAFT1:
        raise ReportFailure((Diagnostic(
            "REPORT_UNSUPPORTED_SCHEMA",
            "Draft 1 is a fixed frame. Use the frame reader.",
            source=str(path),
            pointer="/schema",
            expected=DRAFT3,
            actual=schema,
        ),))
    raise ReportFailure((Diagnostic(
        "REPORT_UNSUPPORTED_SCHEMA",
        f"Unsupported report schema {schema!r}.",
        source=str(path),
        pointer="/schema",
        expected=[DRAFT3, DRAFT2],
        actual=schema,
    ),))


def _load_draft3(path: Path, raw: dict[str, Any], registry: ComponentRegistry) -> ReportDocument:
    source = str(path)
    from .contracts import validate_schema

    validate_schema(raw, "report.schema.json", source)
    report_id = raw["report_id"]
    # The shared frame may live one directory above the report folder, as in
    # the draft-3 fixture. References may not climb further than that parent.
    root = path.resolve().parent.parent
    frame_path = resolve_under(path.parent, raw["frame"], source=source, pointer="/frame", root=root)
    frame, frame_raw = load_frame(frame_path)
    catalog = load_catalog(resolve_under(path.parent, raw["formats"], source=source, pointer="/formats", root=root), registry)
    ruler_raw = raw["ruler"]
    ruler = RulerSpec(float(ruler_raw["step"]), float(ruler_raw["major"]), float(ruler_raw["minor_length"]), float(ruler_raw["major_length"]))
    seen: set[str] = set()
    excerpts: dict[str, dict[str, Any]] = {}
    blocks_raw = raw["blocks"]
    blocks = []
    tree = []
    for index, block in enumerate(blocks_raw):
        component, node = _block(
            block, f"/blocks/{index}", report_id, catalog, registry, raw["sources"], seen, excerpts, source,
        )
        blocks.append(component)
        tree.append(node)
    return ReportDocument(
        schema=DRAFT3,
        report_id=report_id,
        title=raw["title"],
        source=source,
        frame=frame,
        frame_raw=frame_raw,
        ruler=ruler,
        blocks=tuple(blocks),
        tree=tuple(tree),
        sources=raw["sources"],
        excerpts=excerpts,
        font_card=raw.get("fonts"),
    )


def _block(raw, pointer, report_id, catalog: FormatCatalog, registry, sources, seen, excerpts, source):
    cid = raw.get("cid")
    kind = raw.get("type")
    if not isinstance(cid, str) or not _CID.fullmatch(cid) or len(cid) > 4:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Invalid component id {cid!r}.",
            report_id=report_id,
            source=source,
            pointer=f"{pointer}/cid",
            actual=cid,
        ),))
    if cid in seen:
        raise ReportFailure((Diagnostic(
            "REPORT_DUPLICATE_CID",
            f"Duplicate component id {cid}.",
            report_id=report_id,
            cid=cid,
            source=source,
            pointer=f"{pointer}/cid",
            actual=cid,
        ),))
    seen.add(cid)
    if "at" in raw:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"{cid} cannot use a fixed position in a flow report.",
            report_id=report_id,
            cid=cid,
            source=source,
            pointer=f"{pointer}/at",
        ),))
    try:
        registration = registry.require(kind)
    except ReportFailure as exc:
        raise ReportFailure(tuple(
            Diagnostic(
                item.code, item.message, report_id, cid, item.format_id, source, f"{pointer}/type", item.expected, kind,
            )
            for item in exc.diagnostics
        )) from exc
    if registration.placement != "flow":
        raise ReportFailure((Diagnostic(
            "REPORT_UNKNOWN_TYPE",
            f"{cid} type {kind!r} is not a flow component.",
            report_id=report_id,
            cid=cid,
            source=source,
            pointer=f"{pointer}/type",
            actual=kind,
        ),))
    requested = raw.get("format")
    card = catalog.resolve(kind, requested, report_id=report_id, cid=cid, pointer=f"{pointer}/format" if requested else pointer)
    identity = BlockIdentity(report_id, cid, kind, pointer)
    if kind == "columns":
        groups = []
        nodes = []
        for index, child in enumerate(raw["children"]):
            built = []
            child_nodes = []
            for block_index, block in enumerate(child["blocks"]):
                component, node = _block(
                    block, f"{pointer}/children/{index}/blocks/{block_index}",
                    report_id, catalog, registry, sources, seen, excerpts, source,
                )
                built.append(component)
                child_nodes.append(node)
            groups.append(tuple(built))
            nodes.append(tuple(child_nodes))
        if len(groups) != len(card.style.spans):
            raise ReportFailure((Diagnostic(
                "REPORT_COLUMN_SPAN",
                f"{cid} has {len(groups)} columns and format {card.ref.format_id!r} declares {len(card.style.spans)}.",
                report_id=report_id,
                cid=cid,
                format_id=card.ref.format_id,
                source=card.ref.origin,
                pointer=pointer,
                expected=len(card.style.spans),
                actual=len(groups),
                unit="column",
            ),))
        content = ColumnContent(tuple(groups))
        node = SourceNode(cid, kind, spans=card.style.spans, children=tuple(nodes), format_id=card.ref.format_id)
        excerpts[cid] = {"format": catalog.raw(card.ref.format_id), "content": _public_block(raw, card.ref.format_id), "origin": card.ref.origin}
        return registration.component(identity, content, card), node
    if kind == "figure":
        source_id = raw["source"]
        if source_id not in sources:
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_SOURCE",
                f"{cid} references unknown figure source {source_id!r}.",
                report_id=report_id,
                cid=cid,
                format_id=card.ref.format_id,
                source=source,
                pointer=f"{pointer}/source",
                expected=sorted(sources),
                actual=source_id,
            ),))
        spec = sources[source_id]
        content = FigureContent(source_id, spec["kind"], float(spec["r"]))
        node = SourceNode(cid, kind, source=source_id, format_id=card.ref.format_id)
        excerpts[cid] = {
            "format": catalog.raw(card.ref.format_id),
            "content": _public_block(raw, card.ref.format_id),
            "source": spec,
            "origin": card.ref.origin,
        }
        return registration.component(identity, content, card), node
    if kind == "table":
        content = TableContent(tuple(raw["header"]), tuple(tuple(row) for row in raw["rows"]))
        node = SourceNode(cid, kind, header=content.header, rows=content.rows, format_id=card.ref.format_id)
    elif kind == "divider":
        content = DividerContent()
        node = SourceNode(cid, kind, format_id=card.ref.format_id)
    else:
        level = heading_level(kind) if kind in HEADING_TYPES else None
        content = TextContent(raw["text"], level)
        node = SourceNode(cid, kind, text=raw["text"], format_id=card.ref.format_id)
    excerpts[cid] = {"format": catalog.raw(card.ref.format_id), "content": _public_block(raw, card.ref.format_id), "origin": card.ref.origin}
    return registration.component(identity, content, card), node


def _public_block(raw: dict[str, Any], format_id: str) -> dict[str, Any]:
    shown = {"cid": raw["cid"], "type": raw["type"], "format": format_id}
    for key in ("text", "source", "header", "rows"):
        if key in raw:
            shown[key] = raw[key]
    if raw["type"] == "columns":
        shown["children"] = [
            [block["cid"] for block in child["blocks"]]
            for child in raw["children"]
        ]
    return shown
