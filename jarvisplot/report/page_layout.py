"""Load page catalogs and check bands, rulers and guide tracks.

Page identity is separate from body identity. The same template CID may
occur on every sheet. Each occurrence gets its own address.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .contracts import (
    PAGE_CHILD_TYPES,
    PAGE_ROOT_TYPES,
    PAGE_SCHEMA,
    BlockIdentity,
    CardRef,
    PageOccurrence,
    ResolvedCard,
    validate_schema,
)
from .diagnostics import Diagnostic, ReportFailure
from .boxes import Box, as_dict, contains, measure_ink, translate, union
from .geometry import Frame
from .validate import LayoutValidator, body_marks, placed_marks, measured_blocks
from .jsonio import canonical_bytes, read_json, resolve_under
from .page_env import PageEnv, bind
from .registry import ComponentRegistry, standard_registry
from .styles import parse_page_style

_CID = re.compile(r"^[A-Z]{2}[0-9]{2}$")
_REQUIRED = ("page_header", "page_footer", "column_ruler", "row_ruler", "height_ruler", "page_grid")


@dataclass(frozen=True)
class PageBook:
    source: str
    content: dict[str, Any]
    nodes: dict[str, Any]
    roots: dict[str, Any]

    def node(self, cid: str) -> Any:
        try:
            return self.nodes[cid]
        except KeyError as exc:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_CID",
                f"Unknown page component {cid}.",
                source=self.source,
                actual=cid,
                expected=sorted(self.nodes),
            ),)) from exc


def load_page_book(frame: Frame, registry: ComponentRegistry | None = None, report_id: str = "page") -> PageBook:
    registry = registry or standard_registry()
    path = resolve_under(Path(frame.folder), frame.components, source=frame.source, pointer="/components")
    raw = read_json(path)
    source = str(path)
    validate_schema(raw, "page-catalog.schema.json", source)
    if raw.get("schema") != PAGE_SCHEMA:
        raise ReportFailure((Diagnostic(
            "REPORT_UNSUPPORTED_SCHEMA",
            f"Unsupported page catalog schema {raw.get('schema')!r}.",
            source=source,
            pointer="/schema",
            expected=PAGE_SCHEMA,
            actual=raw.get("schema"),
        ),))
    cards: dict[str, tuple[dict[str, Any], Path]] = {}
    for key, relative in raw["formats"].items():
        card_path = resolve_under(path.parent, relative, source=source, pointer=f"/formats/{key}")
        card = read_json(card_path)
        validate_schema(card, "page-format.schema.json", str(card_path))
        cards[key] = (card, card_path)
    seen: set[str] = set()
    nodes: dict[str, Any] = {}
    roots: dict[str, Any] = {}

    def build(item: dict[str, Any], pointer: str, *, child: bool) -> Any:
        cid = item.get("cid")
        if not isinstance(cid, str) or not _CID.fullmatch(cid) or cid in seen:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_CID",
                f"Duplicate or invalid page id {cid!r}.",
                report_id=report_id,
                cid=cid if isinstance(cid, str) else None,
                source=source,
                pointer=pointer,
                actual=cid,
            ),))
        seen.add(cid)
        format_id = item.get("format")
        if format_id not in cards:
            raise ReportFailure((Diagnostic(
                "REPORT_MISSING_FORMAT",
                f"{cid} selects unknown page format {format_id!r}.",
                report_id=report_id,
                cid=cid,
                format_id=format_id if isinstance(format_id, str) else None,
                source=source,
                pointer=f"{pointer}/format",
                actual=format_id,
            ),))
        card_raw, card_path = cards[format_id]
        kind = card_raw.get("type")
        is_child = kind in PAGE_CHILD_TYPES
        if child != is_child or kind not in PAGE_CHILD_TYPES + PAGE_ROOT_TYPES:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_CID",
                f"{cid} has an invalid parent for type {kind!r}.",
                report_id=report_id,
                cid=cid,
                format_id=format_id,
                source=str(card_path),
                pointer="/type",
                expected="page child" if child else "page root",
                actual=kind,
            ),))
        try:
            style = parse_page_style(card_raw)
        except ReportFailure as exc:
            raise ReportFailure(tuple(
                Diagnostic(
                    item_error.code, item_error.message, report_id, cid, format_id, str(card_path),
                    item_error.pointer, item_error.expected, item_error.actual, item_error.unit,
                )
                for item_error in exc.diagnostics
            )) from exc
        digest = hashlib.sha256(canonical_bytes(card_raw)).hexdigest()
        ref = CardRef(format_id, PAGE_SCHEMA, str(card_path), digest)
        resolved = ResolvedCard(ref, kind, style)
        identity = BlockIdentity(report_id, cid, kind, pointer)
        if kind in {"page_header", "page_footer"}:
            from .page_env import BandContent, PlacedChild

            children = []
            for index, spec in enumerate(style.children):
                leaf = build(
                    {
                        "cid": spec.cid,
                        "format": spec.format_id,
                        "visible": spec.visible,
                        "text": spec.text,
                        "field": spec.field,
                        "label": spec.label,
                        "value": spec.value,
                    },
                    f"{pointer}/children/{index}",
                    child=True,
                )
                children.append(PlacedChild(leaf, spec.column, spec.dx, spec.dy, spec.visible))
            content = BandContent(bool(item.get("visible", True)), tuple(children))
        else:
            from .page_env import LeafContent

            content = LeafContent(
                bool(item.get("visible", True)),
                item.get("text"),
                item.get("field"),
                item.get("label"),
                item.get("value"),
            )
        component = registry.component_for(kind)(identity, content, resolved)
        nodes[cid] = component
        return component

    for index, item in enumerate(raw["components"]):
        component = build(item, f"/components/{index}", child=False)
        if component.identity.type in roots:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_CID",
                f"Duplicate page service {component.identity.type}.",
                report_id=report_id,
                cid=component.identity.cid,
                source=source,
                pointer=f"/components/{index}",
                actual=component.identity.type,
            ),))
        roots[component.identity.type] = component
    for kind in _REQUIRED:
        if kind not in roots:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_CID",
                f"The page catalog is missing {kind}.",
                report_id=report_id,
                source=source,
                expected=list(_REQUIRED),
                actual=sorted(roots),
            ),))
    return PageBook(source, raw["content"], nodes, roots)


def make_env(book: PageBook, frame: Frame, fonts, ruler, sheet: int, total: int, *, content_h: float | None = None, full_frame: bool = False, manual: str | None = None) -> PageEnv:
    content = book.content
    values: dict[str, Any] = {
        "icon": frame.icon,
        "title": frame.title,
        "subtitle": frame.subtitle,
        "columns": frame.columns,
        "rows": frame.rows,
        "module_w": frame.module_w,
        "module_h": frame.module_h,
        "cell": frame.cell,
        "gutter": frame.gutter,
        "width": frame.content_w,
        "height": frame.content_h,
        "paper": content["paper"],
        # PageBandComponent reserves the vertical margin on each side of the body.
        "header_height": f"{frame.margin_y:.2f}",
        "footer_height": f"{frame.margin_y:.2f}",
        "side_margin": f"{frame.margin_x:.2f}",
        "page": str(sheet).zfill(int(content["page_digits"])),
        "total": str(total).zfill(int(content["page_digits"])),
        "labels": {key: label for key, label in frame.footer_labels},
        "step": ruler.step,
        "major": ruler.major,
        "minor_length": ruler.minor_length,
        "major_length": ruler.major_length,
    }
    if manual:
        key = f"manual_{manual}"
        if key not in content or "manual_title" not in content:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BINDING",
                f"The page catalog has no {key!r} text.",
                source=book.source,
                pointer=f"/content/{key}",
                actual=manual,
            ),))
        values["title"] = content["manual_title"]
        values["subtitle"] = content[key]
    layout_key = "frame_layout" if full_frame else "layout"
    values["layout"] = bind(content[layout_key], values, source=book.source)
    return PageEnv(
        frame=frame,
        fonts=fonts,
        values=values,
        content_h=frame.content_h if content_h is None else content_h,
        cap=frame.cap_pt,
        sheet=sheet,
        full_frame=full_frame,
    )


@dataclass(frozen=True)
class SheetPlan:
    """Validated paint layers for one sheet. Renderers consume these tuples."""

    occurrences: tuple[Any, ...] = ()
    furniture: tuple[Any, ...] = ()
    underlay: tuple[Any, ...] = ()
    annotations: tuple[Any, ...] = ()
    grid: tuple[Any, ...] = ()
    columns: tuple[Any, ...] = ()
    rows: tuple[Any, ...] = ()
    marks: tuple[Any, ...] = ()


def compose_page(book: PageBook, env: PageEnv, placed=(), *, guides=True, report_id=None,
                 furniture=True, grid=True, heights=True) -> SheetPlan:
    """Compose the actual layers and validate their measured owners before painting."""
    from .ops import AlphaOp, RectOp

    occurrences = []
    protected, labels, strokes = [], [], []
    bands = []
    frame = env.frame

    def layer(kind, *args):
        node = book.roots[kind]
        if not node.content.visible or (kind == "row_ruler" and not env.full_frame):
            occurrences.append(_hidden(env, node))
            return ()
        drawing = node.compose(env, *args)
        records, marks = _measure_page_tree(book, env, drawing, node, report_id)
        occurrences.extend(records)
        if kind in ("page_header", "page_footer"):
            protected.extend(marks)
        elif kind != "page_grid":
            for mark in marks:
                if mark.role in ("dimension", "tick"):
                    strokes.append(mark)
                elif mark.segment is None and mark.role != "group_fill":
                    labels.append(mark)
        return drawing.operations

    if furniture:
        for kind in ("page_header", "page_footer"):
            bands.extend(layer(kind))
    columns = rows = underlay = annotations = ()
    if guides:
        columns = layer("column_ruler")
        rows = layer("row_ruler")
        if grid:
            underlay = layer("page_grid", _grid_regions(env, placed))
            if underlay:
                wash = book.roots["page_grid"].card.style.wash
                underlay += (AlphaOp(wash, (RectOp(0, 0, frame.content_w, env.content_h, fill="#FFFFFF"),)),)
        if heights:
            annotations = layer("height_ruler", placed)
            height_ruler = book.roots["height_ruler"]
            if furniture and height_ruler.content.visible and height_ruler.card.style.boxes:
                from .render.guides import component_outlines

                annotations += tuple(component_outlines(
                    height_ruler.card.style.boxes, env, furniture=occurrences,
                ))
    blocks = measured_blocks(placed, env.fonts)
    body = body_marks(blocks)
    paper = Box(-frame.margin_x, -frame.margin_y, frame.paper_w,
                env.content_h + 2 * frame.margin_y, "body")
    for mark in body:
        if not contains(paper, mark.box):
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BOUNDS", f"{mark.owner} ink leaves the page.",
                cid=mark.owner, sheet=env.sheet, report_id=report_id, scope="body",
                expected=as_dict(paper), actual=as_dict(mark.box), unit="pt",
            ),))
    LayoutValidator().check_sheet(env, report_id, book, protected, labels, strokes, body)
    return SheetPlan(tuple(occurrences), tuple(bands), underlay + columns + rows, annotations,
                     underlay, columns, rows, tuple(protected + labels + strokes))


def _hidden(env, node):
    return PageOccurrence(env.sheet, node.identity.cid, node.identity.type,
                          node.card.ref.format_id, f"sheet {env.sheet} / {node.identity.cid}",
                          0, 0, 0, 0, False)


def _grid_regions(env, placed):
    if env.full_frame:
        return ((0.0, 0.0, env.frame.content_w, env.content_h),)
    return tuple((b.x, b.y, b.w, b.measured.content_h) for b in placed if b.type == "figure")


def _measure_page_tree(book, env, drawing, node, report_id):
    """Match operations by ownership. A container receives its children's union."""
    root, *children = drawing.occurrences
    frame = env.frame
    paper = Box(-frame.margin_x, -frame.margin_y, frame.paper_w, env.content_h + 2 * frame.margin_y, "body")
    guide = node.placement == "guide"
    region = paper if guide else Box(root.x, root.y, root.w, root.h, "body")
    claimed = {id(op) for child in children for op in child.operations}
    own = tuple(op for op in drawing.operations if id(op) not in claimed)
    root = replace(root, operations=own, role="guide" if guide else "band")
    marks = []
    records = []
    child_ink = []

    def physical(box):
        shifted = translate(box, frame.margin_x, frame.margin_y, "sheet")
        return (shifted.x, shifted.y, shifted.w, shifted.h)

    for item in (*children, root):
        owner = book.nodes[item.cid]
        if not item.visible:
            records.append(replace(item, parent_id=root.address))
            continue
        primitives, ink, error = measure_ink(item.operations, env.fonts)
        if error:
            raise ReportFailure((Diagnostic(error, f"Unknown ink for {item.address}.",
                                            cid=item.cid, sheet=env.sheet, scope="page"),))
        if item is root:
            ink = union([ink, *child_ink])
            slot = region
        else:
            if ink:
                child_ink.append(ink)
            slot = Box(item.x, item.y, item.w, item.h, "body")
        if ink and not contains(region, ink):
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BOUNDS", f"{item.address} ink leaves its assigned region.",
                report_id=report_id, cid=item.cid, source=owner.card.ref.origin,
                pointer=owner.identity.pointer, sheet=env.sheet, scope="page", role=item.role,
                card_pointer=next((p.operation.card_pointer for p in primitives
                                   if getattr(p.operation, "card_pointer", None) and p.visible
                                   and not contains(region, p.visible)), "/style"),
                expected=as_dict(region), actual=as_dict(ink), unit="pt",
            ),))
        # The nominal line box may exclude a bearing. Reserve its actual
        # optical extent inside the parent after physical containment passes.
        bounds = union([slot, ink]) if ink else slot
        x, y, w, h = physical(slot)
        records.append(replace(item, x=x, y=y, w=w, h=h, allocation=physical(bounds),
                               content=physical(bounds), ink=physical(ink) if ink else None,
                               source=owner.card.ref.origin, pointer=owner.identity.pointer,
                               space="sheet", scope="guide" if guide else "page"))
        if node.kind == "page_grid":
            continue
        name = item.address.split(" / ", 1)[1]
        for primitive in primitives:
            op = primitive.operation
            if guide and item is root and op.role not in ("dimension", "tick"):
                # Local block-edge indicators and column washes are underlays.
                continue
            label = name
            if op.role in ("index", "reading", "dimension", "tick", "label", "value"):
                label += f" / {op.role}"
            marks.extend(placed_marks(label, (primitive,)))
    return (records[-1], *records[:-1]), marks
