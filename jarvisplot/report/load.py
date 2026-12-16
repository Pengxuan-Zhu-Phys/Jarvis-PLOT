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
from .figures import CARD_LOADERS
from .geometry import Frame, load_frame
from .jsonio import read_json, resolve_under
from .registry import ComponentRegistry, standard_registry
from .resources import fixture_root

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
    book_title: str | None = None


def load_report(path: Path, registry: ComponentRegistry | None = None) -> ReportDocument:
    """Load a single sheet for callers that require one body."""
    documents = load_reports(path, registry)
    if len(documents) != 1:
        raise ReportFailure((Diagnostic(
            "REPORT_SCHEMA", "This operation requires a single report sheet.",
            source=str(path), pointer="/pages",
        ),))
    return documents[0]


def load_reports(path: Path, registry: ComponentRegistry | None = None) -> tuple[ReportDocument, ...]:
    """Read an ordered set of explicit sheets with shared cards and figure sources."""
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ReportFailure((Diagnostic("REPORT_SCHEMA", "A report must be a JSON object.", source=str(path)),))
    schema = raw.get("schema")
    if schema == DRAFT3:
        return _load_draft3(path, raw, registry or standard_registry())
    if schema == DRAFT2:
        from .draft2 import load_draft2

        return (load_draft2(path, raw, registry or standard_registry()),)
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


def _report_card(path, raw, field, root):
    value = raw[field]
    if value.startswith("@report/"):
        return resolve_under(fixture_root(), value.removeprefix("@report/"), source=str(path), pointer=f"/{field}")
    return resolve_under(path.parent, value, source=str(path), pointer=f"/{field}", root=root)


def _load_draft3(path: Path, raw: dict[str, Any], registry: ComponentRegistry) -> tuple[ReportDocument, ...]:
    source = str(path)
    from .contracts import validate_schema

    validate_schema(raw, "report.schema.json", source)
    # The shared frame may live one directory above the report folder, as in
    # the draft-3 fixture. References may not climb further than that parent.
    root = path.resolve().parent.parent
    frame_path = _report_card(path, raw, "frame", root)
    frame, frame_raw = load_frame(frame_path)
    catalog = load_catalog(_report_card(path, raw, "formats", root), registry)
    ruler_raw = raw["ruler"]
    ruler = RulerSpec(float(ruler_raw["step"]), float(ruler_raw["major"]), float(ruler_raw["minor_length"]), float(ruler_raw["major_length"]))
    layouts = {}
    publication = []
    by_path = {}
    for key, spec in raw["sources"].items():
        if spec["kind"] == "publication_yaml":
            yaml_path = resolve_under(path.parent, spec["card"], source=source, pointer=f"/sources/{key}/card")
            publication.append((key, yaml_path, spec))
            continue
        loader = CARD_LOADERS.get(spec["kind"])
        if loader is not None:
            card = resolve_under(path.parent, spec["card"], source=source, pointer=f"/sources/{key}/card")
            identity = (spec["kind"], card)
            if identity not in by_path:
                by_path[identity] = loader(card, frame)
            layouts[key] = by_path[identity]
    if publication:
        from .publication_source import load_publication_sources

        layouts.update(load_publication_sources(publication))
    if "pages" not in raw:
        return (_document(raw, raw, "/blocks", source, catalog, registry, frame, frame_raw, ruler, layouts),)
    return tuple(
        _document(raw, page, f"/pages/{index}/blocks", source, catalog, registry, frame, frame_raw, ruler, layouts)
        for index, page in enumerate(raw["pages"])
    )


def _document(raw, page, pointer, source, catalog, registry, frame, frame_raw, ruler, layouts):
    report_id = raw["report_id"]
    seen: set[str] = set()
    excerpts: dict[str, dict[str, Any]] = {}
    blocks = []
    tree = []
    for index, block in enumerate(page["blocks"]):
        component, node = _block(
            block, f"{pointer}/{index}", report_id, catalog, registry, raw["sources"], seen, excerpts, source, layouts,
        )
        blocks.append(component)
        tree.append(node)
    return ReportDocument(
        schema=DRAFT3,
        report_id=report_id,
        title=page["title"],
        source=source,
        frame=frame,
        frame_raw=frame_raw,
        ruler=ruler,
        blocks=tuple(blocks),
        tree=tuple(tree),
        sources=raw["sources"],
        excerpts=excerpts,
        font_card=raw.get("fonts"),
        book_title=raw["title"] if "pages" in raw else None,
    )


def _block(raw, pointer, report_id, catalog: FormatCatalog, registry, sources, seen, excerpts, source, layouts):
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
                    report_id, catalog, registry, sources, seen, excerpts, source, layouts,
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
        if source_id in layouts:
            content = FigureContent(source_id, spec["kind"], layout=layouts[source_id], view=spec["view"])
        else:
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
        rows = raw["rows"]
        if isinstance(rows, dict):
            layout = layouts.get(rows["source"])
            if layout is None:
                raise ReportFailure((Diagnostic(
                    "REPORT_FIGURE_SOURCE", "A figure table needs a card-backed source.",
                    report_id=report_id, cid=cid, pointer=f"{pointer}/rows/source", actual=rows["source"],
                ),))
            if "axis_sides" in rows:
                rows = layout.axis_rows(rows["axis_sides"])
            else:
                part = rows.get("part")
                rows = layout.dimensions(rows["components"])
                if part:
                    rows = tuple(rows)
                    midpoint = (len(rows) + 1) // 2
                    rows = rows[:midpoint] if part == 1 else rows[midpoint:]
        content = TableContent(tuple(raw["header"]), tuple(tuple(row) for row in rows))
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
