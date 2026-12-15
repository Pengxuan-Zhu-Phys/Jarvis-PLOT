"""Actual-size comparison of two page catalogs.

Both pages use the production page components. The callout geometry lives
in ``page-proof.json``.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .contracts import RulerSpec
from .diagnostics import Diagnostic, ReportFailure
from .export import publish_bytes
from .fonts import load_font_book
from .geometry import load_frame
from .jsonio import read_json
from .boxes import Box
from .editorial import PageBuilder, paint_pages
from .page_env import bind
from .page_layout import compose_page, load_page_book, make_env
from .resources import fixture_root


def build_proof(out: Path, frame_path: Path | None = None) -> dict[str, Any]:
    chrome = read_json(fixture_root() / "page-proof.json")
    frame_path = frame_path or (fixture_root() / "a4-frame.json")
    frame, _raw = load_frame(frame_path)
    fonts = load_font_book()
    ruler = _ruler(chrome.get("ruler") or {}, frame)
    from reportlab.pdfgen.canvas import Canvas

    catalogs = chrome["catalogs"]
    pages = []
    for number, relative in enumerate(catalogs, start=1):
        book = load_page_book(replace(frame, components=relative), report_id="page-proof")
        pages.append(_page(frame, book, fonts, ruler, chrome, relative, number, len(catalogs)))
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(frame.paper_w, frame.paper_h), invariant=True, pageCompression=1)
    pdf.setTitle("Jarvis-PLOT / Page components")
    pdf.setAuthor("Jarvis-PLOT")
    paint_pages(pdf, tuple(pages), frame, fonts)
    pdf.save()
    name = "JarvisPLOT-Page-Components.pdf"
    publish_bytes({out / name: buffer.getvalue()})
    return {"pages": len(catalogs), "outputs": [name], "directory": str(out)}


def _page(frame, book, fonts, ruler, chrome, catalog: str, number: int, total: int):
    colors = chrome["colors"]
    faces = chrome["fonts"]
    page = PageBuilder(frame, fonts, number, f"sample{number}", catalog)
    env = make_env(book, frame, fonts, ruler, number, total, full_frame=True)
    sheet = compose_page(book, env, grid=False, heights=False, report_id="page-proof")
    page.commands.extend((sheet.underlay, sheet.furniture))
    page.external.extend(sheet.marks)
    page.text(0, 15, chrome["title"], 27, faces["title"], colors["ink"])
    page.text(344, 20, f"PROOF   /   {number:02}", 10, faces["semi"], colors["rose"])
    page.text(344, 38, Path(catalog).name, 9, faces["reg"], colors["blue"])
    page.text(0, 57, chrome["note"], 10, faces["body"], colors["muted"], frame.content_w)
    page.rule(0, 0, frame.content_w, colors["rule"])
    for panel in chrome["panels"]:
        _panel(page, frame, book, sheet, chrome, panel)
    page.rule(0, chrome["closing_rule"], frame.content_w, colors["rule"])
    frame_name = Path(frame.source).name
    page.text(0, chrome["closing_y"], chrome["frame_label"].replace("{frame}", frame_name), 8, faces["semi"], colors["blue"])
    page.text(258, chrome["closing_y"], chrome["cards_label"].replace("{catalog}", catalog), 8, faces["semi"], colors["blue"])
    page.text(0, chrome["footer_y"], chrome["footer_note"], 9.5, faces["body"], colors["ink"], frame.content_w)
    page.rule(0, chrome["bottom_rule"], frame.content_w, colors["navy"], 1.15)
    return page.finish()


def _panel(page, frame, book, sheet, chrome, panel: dict[str, Any]) -> None:
    colors = chrome["colors"]
    faces = chrome["fonts"]
    page.rule(0, panel["rule_y"], frame.content_w, colors["rule"])
    page.text(0, panel["rule_y"] + 14, panel["title"], 13, faces["title"], colors["navy"])
    page.text(258, panel["rule_y"] + 16, panel["scale"], 9, faces["semi"], colors["rose"])
    left, top, width, height = panel["fill"]
    page.fill(left, top, width, height, colors["pale"])
    _detail(page, frame, sheet, panel)
    label_x, value_x = chrome["fact_x"]
    for index, fact in enumerate(panel["facts"]):
        y = panel["facts_y"] + index * chrome["fact_step"]
        page.text(label_x, y, fact["label"], 7.7, faces["semi"], colors["muted"])
        page.text(value_x, y, _fact(book, frame, fact), 8, faces["reg"], colors["ink"])
    page.text(0, panel["caption_y"], panel["caption"], 9.5, faces["body"], colors["muted"], frame.content_w)


def _detail(page, frame, sheet, panel: dict[str, Any]) -> None:
    source = panel["source"]
    x = float(source["x"])
    y = _anchor(source["anchor"], float(source["y"]), frame)
    width = float(source["w"])
    height = float(source["h"])
    dest_x, dest_y = panel["dest"]
    zoom = float(panel["zoom"])
    layer = panel["layer"]
    if layer == "furniture":
        operations = sheet.furniture
    elif layer == "column_ruler":
        operations = sheet.columns
    elif layer == "row_ruler":
        operations = sheet.rows
    else:
        raise ReportFailure((Diagnostic(
            "REPORT_SCHEMA",
            f"Unknown page-proof layer {layer!r}.",
            actual=layer,
            expected=["furniture", "column_ruler", "row_ruler"],
        ),))
    page.detail(operations, Box(dest_x, dest_y, width * zoom, height * zoom),
                x, y, zoom, Box(*panel["fill"]))


def _fact(book, frame, fact: dict[str, Any]) -> str:
    spec = fact["select"]
    root = book.roots[spec["root"]]
    node = root
    kind = spec.get("type")
    if kind is not None:
        matches = [child.component for child in root.content.children if child.component.identity.type == kind]
        node = matches[int(spec.get("index", 0))]
    return bind(fact["text"], _values(node, spec, frame), cid=node.identity.cid, source=node.card.ref.origin)


def _values(node, spec: dict[str, Any], frame) -> dict[str, Any]:
    style = node.card.style
    face_name = spec.get("face")
    target = style if face_name is None else getattr(style, face_name)
    mark = spec.get("mark")
    if mark and face_name and hasattr(style, "marks"):
        override = dict(style.marks).get(str(mark))
        if override is not None:
            from .components.rulers import _merge

            target = SimpleNamespace(**_merge(getattr(style, face_name), getattr(override, face_name)))
    data: dict[str, Any] = {}
    if hasattr(target, "__dataclass_fields__"):
        data.update(asdict(target))
    elif isinstance(target, SimpleNamespace):
        data.update(vars(target))
    data["origin"] = Path(node.card.ref.origin).name
    data["cid"] = node.identity.cid
    if hasattr(style, "value_offset"):
        data["value_offset_y"] = style.value_offset[1]
    if data.get("cap_pt") is None:
        data["cap_pt"] = frame.cap_pt
    return {key: value for key, value in data.items() if isinstance(value, (str, int, float, bool)) or value is None}


def _anchor(name: str, shift: float, frame) -> float:
    if name == "top-margin":
        return -frame.margin_y + shift
    if name == "bottom":
        return frame.content_h + shift
    if name == "content":
        return shift
    raise ReportFailure((Diagnostic(
        "REPORT_SCHEMA",
        f"Unknown page-proof anchor {name!r}.",
        actual=name,
        expected=["top-margin", "content", "bottom"],
    ),))


def _ruler(raw: dict[str, Any], frame) -> RulerSpec:
    minor = float(raw.get("minor_length", 1))
    major = float(raw.get("major_length", minor + 1))
    if major <= minor:
        raise ReportFailure((Diagnostic(
            "REPORT_RULER",
            "The major tick must be longer than the minor tick.",
            actual=major,
            expected=minor,
            unit="pt",
        ),))
    return RulerSpec(frame.cell, frame.cell * 5, minor, major)
