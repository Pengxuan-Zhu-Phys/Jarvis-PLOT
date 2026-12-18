"""Public report operations.

Callers measure once and can paint Print and Design from that plan. A
failed paint leaves the previous files in place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .diagnostics import ReportFailure
from .export import card_source, export_documents, layout_records, publish_bytes
from .figures import AnalyticalFigures
from .fonts import load_font_book
from .layout import layout_blocks, make_context
from .load import ReportDocument, load_report, load_reports
from .page_layout import PageBook, compose_page, load_page_book, make_env
from .resources import fixture_root


@dataclass(frozen=True)
class LayoutPlan:
    document: ReportDocument
    blocks: tuple[Any, ...]
    page: PageBook
    fonts: Any
    targets: tuple[str, ...] = ("print", "design")
    paint: tuple[Any, ...] = ()
    sheet: Any = None
    repeated_addresses: tuple[str, ...] = ()

    @property
    def frame(self):
        return self.document.frame

    @property
    def ruler(self):
        return self.document.ruler

    @property
    def report_id(self) -> str:
        return self.document.report_id


def resolve_targets(*, design: bool = False, both: bool = False) -> tuple[str, ...]:
    """Print is the default. ``both`` asks for the shared plan and Design."""
    if both:
        return ("print", "design")
    if design:
        return ("design",)
    return ("print",)


def prepare(path: Path, *, targets: tuple[str, ...] = ("print", "design")) -> LayoutPlan:
    """Load, measure and validate one report. Nothing is written.

    The default keeps Design guides so existing callers still see track
    and collision failures. ``build_report`` passes only the requested
    targets. A print-only request does not compose hidden guides.
    """
    try:
        return _prepare(load_report(path), targets, 1, 1)
    except ReportFailure as exc:
        target = targets[0] if len(targets) == 1 else "both"
        raise ReportFailure(tuple(replace(d, target=d.target or target) for d in exc.diagnostics)) from exc


def _prepare_pages(path, targets):
    try:
        documents = load_reports(path)
        # One immutable face selection per card and build. A subsequent
        # build starts empty so font and card edits are visible immediately.
        books = {}
        return tuple(
            _prepare(document, targets, index, len(documents), books)
            for index, document in enumerate(documents, 1)
        )
    except ReportFailure as exc:
        target = targets[0] if len(targets) == 1 else "both"
        raise ReportFailure(tuple(replace(d, target=d.target or target) for d in exc.diagnostics)) from exc


def _prepare(document, targets, index, total, books=None):
    from .validate import LayoutValidator, measured_blocks

    fonts = _fonts_for(document, books)
    context = make_context(document.frame, fonts, AnalyticalFigures(), document.report_id, document.ruler)
    blocks = measured_blocks(layout_blocks(document.blocks, context), fonts)
    diagnostics = LayoutValidator().check_body(blocks, fonts, document.report_id)
    if diagnostics:
        raise ReportFailure(diagnostics)
    page = load_page_book(document.frame, report_id=document.report_id)
    guides = "design" in targets
    env = make_env(page, document.frame, fonts, document.ruler, index, total)
    sheet = compose_page(page, env, blocks, guides=guides, report_id=document.report_id)

    return LayoutPlan(
        document, blocks, page, fonts, targets, _freeze(blocks), sheet,
        # Inspection projects identities only. No second sheet is painted.
        tuple(f"sheet {env.sheet + 1} / {item.address.partition(' / ')[2]}" for item in sheet.occurrences),
    )


def _fonts_for(document, books=None):
    card = Path(document.source).parent / document.font_card if document.font_card else None
    if books is None:
        return load_font_book(card=card)
    if card not in books:
        books[card] = load_font_book(card=card)
    return books[card]


def _freeze(blocks) -> tuple[Any, ...]:
    """Wrap each figure in the defensive content clip after validation."""
    from .ops import ClipOp

    frozen = []
    for block in blocks:
        operations = block.measured.operations
        if block.type == "figure" and operations:
            clip = ClipOp(0.0, 0.0, block.w, block.measured.content_h, operations, role="protect")
            frozen.append(replace(block, measured=replace(block.measured, operations=(clip,))))
        else:
            frozen.append(block)
    return tuple(frozen)


def build_report(path: Path, out: Path, *, design: bool = False, both: bool = False) -> dict[str, Any]:
    """Publish print and, when requested, design PDFs plus the body export."""
    targets = resolve_targets(design=design, both=both)
    plans = _prepare_pages(path, targets)
    first = plans[0]
    from .render.pdf import render_pdf, render_pages
    from .render.png import figure_pngs

    payloads: dict[Path, bytes] = {}
    for target in targets:
        label = target.capitalize()
        name = f"JarvisPLOT-Flow-{label}.pdf"
        if first.document.book_title:
            data = render_pages(plans, design=target == "design", title=first.document.book_title)
        else:
            title = f"{first.document.title} / {label}"
            data = render_pdf(first, design=target == "design", title=title, bookmarks=True)
        payloads[out / name] = data
    for index, plan in enumerate(plans, 1):
        directory = out / "pages" / f"{index:02d}" if plan.document.book_title else out
        assets = export_documents(plan.document, plan.blocks, plan.fonts)
        page_data = [_occurrence_record(item) for item in plan.sheet.occurrences]
        assets["page.layout.json"] = (json.dumps(page_data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        assets.update(figure_pngs(plan))
        payloads.update({directory / name: data for name, data in assets.items()})
    publish_bytes(payloads)
    result = {
        "report_id": first.report_id,
        "outputs": [str(path.relative_to(out)) for path in payloads],
        "blocks": sum(len(plan.blocks) for plan in plans),
        "targets": list(targets),
        "directory": str(out),
    }
    if first.document.book_title:
        result["pages"] = len(plans)
    return result


def validate_report(path: Path, *, design: bool = False, both: bool = False) -> dict[str, Any]:
    targets = resolve_targets(design=design, both=both)
    plans = _prepare_pages(path, targets)
    first = plans[0]
    result = {
        "ok": True,
        "report_id": first.report_id,
        "schema": first.document.schema,
        "blocks": sum(len(plan.blocks) for plan in plans),
        "page_components": len(first.page.nodes),
        "targets": list(targets),
    }
    if first.document.book_title:
        result["pages"] = len(plans)
    return result


def inspect_report(path: Path, *, design: bool = False, both: bool = False) -> dict[str, Any]:
    targets = resolve_targets(design=design, both=both)
    plans = _prepare_pages(path, targets)
    result = _inspect_sheet(plans[0], targets)
    if plans[0].document.book_title:
        pages = [_inspect_sheet(plan, targets) for plan in plans]
        result["pages"] = [
            {"sheet": number, "title": plan.document.title, "blocks": sheet["blocks"],
             "occurrences": sheet["occurrences"]}
            for number, (plan, sheet) in enumerate(zip(plans, pages), 1)
        ]
        result["blocks"] = [
            {**block, "sheet": page["sheet"]}
            for page in result["pages"] for block in page["blocks"]
        ]
        result["occurrences"] = [item for page in pages for item in page["occurrences"]]
        result["repeated_sheet"] = []
    return result


def _inspect_sheet(plan, targets):
    origins = {block.cid: block.measured.card.origin for block in plan.blocks}
    inspected_blocks = []
    for record in layout_records(plan.blocks, plan.fonts):
        item = dict(record)
        item["origin"] = origins[item["cid"]]
        inspected_blocks.append(item)
    return {
        "report_id": plan.report_id,
        "schema": plan.document.schema,
        "blocks": inspected_blocks,
        "page": [
            {
                "cid": node.identity.cid,
                "type": node.identity.type,
                "format_id": node.card.ref.format_id,
                "visible": node.content.visible,
                "origin": node.card.ref.origin,
            }
            for node in plan.page.nodes.values()
        ],
        "occurrences": [_occurrence_record(item) for item in plan.sheet.occurrences],
        "repeated_sheet": list(plan.repeated_addresses),
        "targets": list(targets),
    }


def reference_report() -> Path:
    return fixture_root() / "report-components" / "report.json"


def reference_manual() -> Path:
    return fixture_root() / "component.manual.flow3.json"


def reference_frame() -> Path:
    return fixture_root() / "frame-only.json"


def reference_example() -> Path:
    return fixture_root() / "report.example.json"


def build_manual(path: Path, out: Path, *, cid: str | None = None) -> dict[str, Any]:
    from .manual import build_manual as render

    return render(path, out, cid=cid)


def build_frame(path: Path, out: Path) -> dict[str, Any]:
    from .draft1 import build_frame as render

    return render(path, out)


def build_proof(out: Path, frame: Path | None = None) -> dict[str, Any]:
    from .page_proof import build_proof as render

    return render(out, frame)


def _box_record(value) -> dict[str, float] | None:
    if value is None:
        return None
    x, y, w, h = value
    return {"x": x, "y": y, "w": w, "h": h}


def _occurrence_record(item) -> dict[str, Any]:
    return {
        "sheet": item.sheet,
        "cid": item.cid,
        "occurrence_id": item.address,
        "parent_id": item.parent_id,
        "source": card_source(item.source),
        "pointer": item.pointer,
        "type": item.type,
        "role": item.role,
        "scope": item.scope,
        "space": item.space,
        "format_id": item.format_id,
        "address": item.address,
        "x": item.x,
        "y": item.y,
        "w": item.w,
        "h": item.h,
        "visible": item.visible,
        "allocation": _box_record(item.allocation),
        "content": _box_record(item.content),
        "ink": _box_record(item.ink),
    }


def _occurrence_dict(item) -> dict[str, Any]:
    return _occurrence_record(item)


def layout_payload(path: Path) -> list[dict[str, Any]]:
    plan = prepare(path)
    return layout_records(plan.blocks, plan.fonts)


__all__ = [
    "LayoutPlan",
    "ReportFailure",
    "build_frame",
    "build_manual",
    "build_proof",
    "build_report",
    "inspect_report",
    "layout_payload",
    "prepare",
    "reference_example",
    "reference_frame",
    "reference_manual",
    "reference_report",
    "validate_report",
]
