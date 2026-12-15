"""Fixed-slot draft-1 frames.

Draft 1 places items on module cells. It does not use the flow allocator.
The same PDF painter draws the page components and the item operations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .contracts import BlockIdentity, CardRef, MeasuredBlock, PlacedBlock, RulerSpec, validate_schema
from .diagnostics import Diagnostic, ReportFailure
from .export import publish_bytes
from .fonts import load_font_book
from .geometry import load_frame
from .jsonio import read_json, resolve_under
from .ops import LineOp
from .textflow import text_runs, layout_text
from .contracts import TextStyle
from .validate import LayoutValidator, measured_blocks
from .page_layout import compose_page, load_page_book
from .resources import fixture_root

DRAFT1 = "jarvisplot.report/draft-1"
STYLES = "jarvisplot.report-draft1-styles/draft-1"


@dataclass(frozen=True)
class FixedPage:
    page_id: str
    blocks: tuple[PlacedBlock, ...]


@dataclass(frozen=True)
class FixedDocument:
    source: str
    title: str
    frame: Any
    page: Any
    fonts: Any
    ruler: RulerSpec
    design: bool
    pages: tuple[FixedPage, ...]


def load_fixed(path: Path) -> FixedDocument:
    """Read a draft-1 frame or fixed example. Flow reports use ``load_report``."""
    raw = read_json(path)
    source = str(path)
    if not isinstance(raw, dict):
        raise ReportFailure((Diagnostic("REPORT_SCHEMA", "A fixed report must be a JSON object.", source=source),))
    if raw.get("schema") != DRAFT1:
        raise ReportFailure((Diagnostic(
            "REPORT_UNSUPPORTED_SCHEMA",
            "The frame reader accepts draft 1 only.",
            source=source,
            pointer="/schema",
            expected=DRAFT1,
            actual=raw.get("schema"),
        ),))
    validate_schema(raw, "draft1.schema.json", source)
    frame_path = resolve_under(path.parent, raw["frame"], source=source, pointer="/frame")
    frame, _frame_raw = load_frame(frame_path)
    styles_path = path.parent / "draft1-styles.json"
    if not styles_path.is_file():
        styles_path = fixture_root() / "draft1-styles.json"
    styles = read_json(styles_path)
    validate_schema(styles, "draft1-styles.schema.json", str(styles_path))
    fonts = load_font_book()
    ruler = _ruler(styles["ruler"], frame, str(styles_path))
    page = load_page_book(frame, report_id=path.stem)
    pages = tuple(
        _page(item, index, frame, fonts, styles, source)
        for index, item in enumerate(raw["pages"])
    )
    return FixedDocument(source, frame.title, frame, page, fonts, ruler, raw["mode"] == "design", pages)


def build_frame(path: Path, out: Path) -> dict[str, Any]:
    """Paint a draft-1 document. Design mode keeps the full reference grid."""
    document = load_fixed(path)
    from .render.pdf import paint_sheet
    from reportlab.pdfgen.canvas import Canvas

    total = len(document.pages)
    sheets = []
    for index, page in enumerate(document.pages, start=1):
        blocks = measured_blocks(page.blocks, document.fonts)
        failures = LayoutValidator().check_body(blocks, document.fonts, page.page_id)
        if failures:
            raise ReportFailure(failures)
        sheet = compose_page(document.page, _env(document, index, total), blocks,
                             guides=document.design, report_id=page.page_id)
        sheets.append(SimpleNamespace(frame=document.frame, fonts=document.fonts,
                                      sheet=sheet, blocks=blocks))
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(document.frame.paper_w, document.frame.paper_h), invariant=True, pageCompression=1)
    pdf.setTitle(f"{document.title} | A4")
    pdf.setAuthor("Jarvis-PLOT")
    for plan in sheets:
        paint_sheet(pdf, plan, design=document.design, bookmarks=False, full_frame=True, manual=None)
        pdf.showPage()
    pdf.save()
    name = "JarvisPLOT-Design-Frame-A4.pdf" if document.design else "JarvisPLOT-Fixed-Report.pdf"
    publish_bytes({out / name: buffer.getvalue()})
    return {"pages": total, "design": document.design, "outputs": [name], "directory": str(out)}


def _env(document: FixedDocument, sheet: int, total: int):
    from .page_layout import make_env

    return make_env(document.page, document.frame, document.fonts, document.ruler, sheet, total, full_frame=True)


def _ruler(raw: dict[str, Any], frame, source: str) -> RulerSpec:
    minor = float(raw["minor_length"])
    major = float(raw["major_length"])
    if major <= minor:
        raise ReportFailure((Diagnostic(
            "REPORT_RULER",
            "The major tick must be longer than the minor tick.",
            source=source,
            pointer="/ruler/major_length",
            expected=minor,
            actual=major,
            unit="pt",
        ),))
    return RulerSpec(frame.cell, frame.cell * 5, minor, major)


def _page(raw: dict[str, Any], page_index: int, frame, fonts, styles: dict[str, Any], source: str) -> FixedPage:
    names: set[str] = set()
    used: set[tuple[int, int]] = set()
    blocks: list[PlacedBlock] = []
    for index, item in enumerate(raw["items"]):
        pointer = f"/pages/{page_index}/items/{index}"
        name = item["id"]
        if name in names:
            raise ReportFailure((Diagnostic(
                "REPORT_DUPLICATE_CID",
                f"Duplicate fixed item {name}.",
                cid=name,
                source=source,
                pointer=pointer,
            ),))
        names.add(name)
        column, row = item["at"]
        span_x, span_y = item["span"]
        if column + span_x - 1 > frame.columns or row + span_y - 1 > frame.rows:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_OVERFLOW",
                f"{name} leaves the content grid.",
                cid=name,
                source=source,
                pointer=pointer,
                expected=[frame.columns, frame.rows],
                actual=[column, row, span_x, span_y],
            ),))
        slots = {(i, j) for i in range(column, column + span_x) for j in range(row, row + span_y)}
        overlap = used & slots
        if overlap:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_COLLISION",
                f"{name} overlaps another fixed item.",
                cid=name,
                source=source,
                pointer=pointer,
                actual=sorted(overlap)[:4],
            ),))
        used.update(slots)
        x = (column - 1) * frame.pitch_x
        y = (row - 1) * frame.pitch_y
        width = span_x * frame.pitch_x - frame.gutter
        height = span_y * frame.pitch_y - frame.gutter
        try:
            if item["type"] == "table":
                operations, content_h = _table(item, frame, fonts, styles["table"], width, name, source, pointer)
            else:
                operations, content_h = _text(item, fonts, styles["text"], width, height, name, source, pointer)
        except ReportFailure as exc:
            raise ReportFailure(tuple(replace(d, cid=name, source=source, sheet=page_index + 1,
                                              pointer=d.pointer or pointer) for d in exc.diagnostics)) from exc
        lane = "first" if column == 1 else "last" if column + span_x - 1 == frame.columns else "middle"
        identity = BlockIdentity(raw["id"], name, item["type"], pointer)
        card = CardRef(item["type"], STYLES, source, "")
        measured = MeasuredBlock(identity, card, width, content_h, height, max(0.0, height - content_h), tuple(operations))
        blocks.append(PlacedBlock(page_index + 1, x, y, None, column - 1, index, lane, measured))
    return FixedPage(raw["id"], tuple(blocks))


def _text(item, fonts, faces, width, height, name, source, pointer):
    face = faces[item["type"]]
    size = float(face["size"])
    line_height = float(face["line_height"])
    font = face["font"]
    color = face["color"]
    style = TextStyle(font, color, size, line_height, 0.0)
    ctx = SimpleNamespace(width=width, fonts=fonts, report_id=name)
    local = layout_text(item["text"], style, ctx, role=item["type"])
    used = local.content_h
    if used > height + 1e-6:
        raise ReportFailure((Diagnostic(
            "REPORT_TEXT_OVERFLOW",
            f"{name} does not fit its slot.",
            cid=name,
            source=source,
            pointer=pointer,
            expected=height,
            actual=used,
            unit="pt",
        ),))
    return local.operations, used


def _table(item, frame, fonts, style, width, name, source, pointer):
    columns = item["columns"]
    rows = item["rows"]
    span_x = item["span"][0]
    span_y = item["span"][1]
    if sum(columns) != span_x or len(rows) != span_y:
        raise ReportFailure((Diagnostic(
            "REPORT_TABLE_SPAN",
            f"{name} does not fill its slot.",
            cid=name,
            source=source,
            pointer=pointer,
            expected=[span_x, span_y],
            actual=[sum(columns), len(rows)],
        ),))
    drop = float(style["rule_drop"])
    if drop >= frame.pitch_y:
        raise ReportFailure((Diagnostic(
            "REPORT_RULE_INSET",
            "The table rule must sit inside its row.",
            cid=name,
            source=source,
            expected=frame.pitch_y,
            actual=drop,
            unit="pt",
        ),))
    operations: list[object] = []
    for row_index, row in enumerate(rows):
        if len(row) != len(columns):
            raise ReportFailure((Diagnostic(
                "REPORT_TABLE_CELL",
                f"{name} row {row_index} does not have one cell per field.",
                cid=name,
                source=source,
                pointer=f"{pointer}/rows/{row_index}",
                expected=len(columns),
                actual=len(row),
            ),))
        face = style["header"] if row_index == 0 else style["body"]
        rule = style["header_rule"] if row_index == 0 else style["body_rule"]
        top = row_index * frame.pitch_y
        x = 0.0
        for field_index, (cell, count) in enumerate(zip(row, columns)):
            limit = count * frame.pitch_x - frame.gutter
            drawn, advance = text_runs(fonts, cell, face["font"], float(face["size"]), face["color"], x, top, role="cell")
            if advance > limit:
                raise ReportFailure((Diagnostic(
                    "REPORT_TABLE_CELL",
                    f"{name} row {row_index} field {field_index} does not fit.",
                    cid=name,
                    source=source,
                    pointer=f"{pointer}/rows/{row_index}/{field_index}",
                    expected=limit,
                    actual=cell,
                    unit="pt",
                ),))
            operations.extend(drawn)
            x += count * frame.pitch_x
        operations.append(LineOp(0.0, top + drop, width, top + drop, rule["color"], float(rule["stroke"]), role="rule"))
    return tuple(operations), span_y * frame.pitch_y - frame.gutter
