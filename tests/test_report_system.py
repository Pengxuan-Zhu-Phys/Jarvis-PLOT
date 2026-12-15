"""Acceptance tests A01–A24 for the report component system."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jarvisplot.report.api import (
    build_frame,
    build_manual,
    build_proof,
    build_report,
    inspect_report,
    prepare,
    reference_example,
    reference_frame,
    reference_manual,
    reference_report,
)
from jarvisplot.report.components.base import AbstractComponent
from jarvisplot.report.components.text import HeadingComponent
from jarvisplot.report.contracts import heading_level
from jarvisplot.report.diagnostics import ReportFailure
from jarvisplot.report.jsonio import read_json
from jarvisplot.report.ops import ClipOp, TextOp
from jarvisplot.report.page_layout import make_env
from jarvisplot.report.render.guides import annotation_operations, design_operations
_SUPPORT = Path(__file__).with_name("report_support.py")
_spec = importlib.util.spec_from_file_location("jarvisplot_report_support", _SUPPORT)
_support = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_support)
body_stream = _support.body_stream
content_stream = _support.content_stream
codes = _support.codes
edit = _support.edit
find = _support.find
geometry = _support.geometry
load = _support.load
placed = _support.placed
save = _support.save
tree = _support.tree

ROOT = Path(__file__).resolve().parents[1]


def _fail(func):
    with pytest.raises(ReportFailure) as caught:
        func()
    return caught.value


def _walk(components):
    for component in components:
        yield component
        children = getattr(component.content, "children", ())
        if component.identity.type == "columns":
            for group in children:
                yield from _walk(group)


@pytest.fixture(scope="module")
def plan():
    return prepare(reference_report())


def test_a01_reference_catalog_draft2_and_mixed_contract(plan, tmp_path):
    for name in ("catalog.schema.json", "format.schema.json", "report.schema.json"):
        assert load(reference_report().parent / name) == load(ROOT / "jarvisplot/schema/report" / name)
    assert len(plan.blocks) == 29
    assert len(plan.page.nodes) == 17
    kinds = {block.type for block in plan.blocks}
    assert {"heading_1", "heading_2", "heading_3", "paragraph", "figure", "table", "columns", "divider"} <= kinds
    draft2 = prepare(ROOT / "jarvisplot/cards/report/report.flow.json")
    assert geometry(draft2) == geometry(plan)
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: data.__setitem__("style", "academic.flow.json"))
    mixed = _fail(lambda: prepare(report))
    assert "REPORT_MIXED_CONTRACT" in codes(mixed)
    flow = root / "report.flow.json"
    edit(flow, lambda data: data.__setitem__("formats", "report-components/catalog.json"))
    assert "REPORT_MIXED_CONTRACT" in codes(_fail(lambda: prepare(flow)))


def test_a02_rejects_invalid_cards_before_painting(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    card = root / "report-components" / "cards" / "heading_1.json"
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    assert "REPORT_DUPLICATE_KEY" in codes(_fail(lambda: read_json(duplicate)))
    edit(card, lambda data: data["style"].__setitem__("weight", 700))
    assert "REPORT_INVALID_FIELD" in codes(_fail(lambda: prepare(report)))
    edit(card, lambda data: data["style"].__setitem__("color", "navy"))
    assert "REPORT_INVALID_FIELD" in codes(_fail(lambda: prepare(report)))
    divider = root / "report-components" / "cards" / "divider.json"
    edit(divider, lambda data: data["style"].__setitem__("height", 0))
    assert "REPORT_INVALID_FIELD" in codes(_fail(lambda: prepare(report)))
    edit(report, lambda data: data.__setitem__("formats", "missing-catalog.json"))
    assert "REPORT_MISSING_FILE" in codes(_fail(lambda: prepare(report)))
    fresh = tree(tmp_path / "again")
    source = fresh / "report-components" / "report.json"
    edit(source, lambda data: find(data, "H101").__setitem__("format", "heading_1.missing"))
    missing = _fail(lambda: prepare(source))
    assert "REPORT_MISSING_FORMAT" in codes(missing)
    assert any(item.cid == "H101" for item in missing.diagnostics)
    edit(source, lambda data: data.__setitem__("frame", "/etc/passwd"))
    assert "REPORT_PATH" in codes(_fail(lambda: prepare(source)))
    edit(source, lambda data: data.__setitem__("frame", "../../a4-frame.json"))
    assert "REPORT_PATH" in codes(_fail(lambda: prepare(source)))


def test_a03_type_mismatch_has_no_fallback(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("type", "poem"))
    assert "REPORT_UNKNOWN_TYPE" in codes(_fail(lambda: prepare(report)))
    root = tree(tmp_path / "rank")
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("format", "heading_2"))
    assert "REPORT_FORMAT_TYPE" in codes(_fail(lambda: prepare(report)))
    root = tree(tmp_path / "table")
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("format", "table"))
    assert "REPORT_FORMAT_TYPE" in codes(_fail(lambda: prepare(report)))


def test_a04_color_and_second_catalog_do_not_move_text(plan, tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    card = root / "report-components" / "cards" / "heading_1.json"

    def add_title(data):
        # H202 is a full-width heading, so the default title card stays on one line.
        # H201 sits in the shorter column, so the compact card does not grow the group.
        find(data, "H202")["type"] = "heading_1"
        find(data, "H202").pop("format", None)
        find(data, "H201")["type"] = "heading_1"
        find(data, "H201")["format"] = "heading_1.compact"

    edit(report, add_title)
    before = prepare(report)
    edit(card, lambda data: data["style"].__setitem__("color", "#112233"))
    after = prepare(report)
    assert geometry(before) == geometry(after)
    titles = [item for item in _walk(after.document.blocks) if item.card.ref.format_id == "heading_1"]
    assert len(titles) >= 2
    assert {item.card.style.color for item in titles} == {"#112233"}
    compact = next(item for item in _walk(after.document.blocks) if item.identity.cid == "H201")
    assert compact.card.ref.format_id == "heading_1.compact"
    assert compact.card.style.color == "#132349"
    other = tmp_path / "catalog-b"
    copied = tree(other)
    alt_report = copied / "report-components" / "report.json"
    alt_card = copied / "report-components" / "cards" / "heading_1.json"
    edit(alt_card, lambda data: data["style"].__setitem__("color", "#ABCDEF"))
    first = prepare(report)
    second = prepare(alt_report)
    assert placed(first, "H101").measured.card.format_id == "heading_1"
    assert next(item.card.style.color for item in _walk(second.document.blocks) if item.identity.cid == "H101") == "#ABCDEF"
    assert placed(first, "P01").y == placed(second, "P01").y == 66


def test_a05_headings_share_one_class(plan):
    with pytest.raises(TypeError):
        AbstractComponent(None, None, None)
    found = {cid: component for component in _walk(plan.document.blocks) if (cid := component.identity.cid) in {"H101", "H201", "H301"}}
    assert set(found) == {"H101", "H201", "H301"}
    assert all(type(component) is HeadingComponent for component in found.values())
    assert [heading_level(found[cid].identity.type) for cid in ("H101", "H201", "H301")] == [1, 2, 3]
    assert [found[cid].card.ref.format_id for cid in ("H101", "H201", "H301")] == ["heading_1", "heading_2", "heading_3"]


def test_a06_line_height_moves_only_the_following_paragraph(plan, tmp_path):
    assert placed(plan, "H101").y == 18
    assert placed(plan, "H101").h == 45
    assert placed(plan, "P01").y == 66
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    card = root / "report-components" / "cards" / "heading_1.json"
    edit(card, lambda data: data["style"].__setitem__("line_height", 50))
    assert placed(prepare(report), "P01").y == 71
    edit(card, lambda data: data["style"].__setitem__("line_height", 45))
    edit(report, lambda data: find(data, "H101").__setitem__("format", "heading_1.compact"))
    moved = prepare(report)
    assert placed(moved, "P01").y == 61
    edit(card, lambda data: data["style"].__setitem__("color", "#445566"))
    assert geometry(prepare(report)) == geometry(moved)


def test_a07_wrapping_allocation_and_overflow(plan, tmp_path):
    captions = [block for block in plan.blocks if block.type == "caption"]
    assert {block.h for block in captions} >= {15, 25}
    one = next(block for block in captions if block.h == 15)
    two = next(block for block in captions if block.h == 25)
    assert one.measured.pad_bottom == 3
    assert two.measured.pad_bottom == 1
    assert all(block.h % 5 == 0 and 0 <= block.measured.pad_bottom < 5 for block in plan.blocks)
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "P01").__setitem__("text", "W" * 80))
    overflow = _fail(lambda: prepare(report))
    assert "REPORT_TEXT_OVERFLOW" in codes(overflow)
    assert any(item.cid == "P01" for item in overflow.diagnostics)


def test_a08_missing_font_and_shared_line_breaks(plan, tmp_path):
    from jarvisplot.report.fonts import load_font_book

    card = tmp_path / "fonts.json"
    card.write_text(json.dumps({
        "schema": "jarvisplot.report-fonts/draft-1",
        "faces": {"Title": "Arial Bold.ttf", "Body": "MissingFace.ttf", "Semi": "FiraCode-SemiBold.ttf", "Reg": "FiraCode-Regular.ttf"},
    }), encoding="utf-8")
    assert "REPORT_FONT_MISSING" in codes(_fail(lambda: load_font_book(card=card)))
    paragraph = placed(plan, "P01")
    painted = [op.text for op in paragraph.measured.operations if isinstance(op, TextOp)]
    assert painted == list(paragraph.measured.lines)
    assert painted
    assert {op.font for op in paragraph.measured.operations if isinstance(op, TextOp)} == {"Body"}


def test_a09_ticks_and_print_design_share_geometry(plan, tmp_path):
    env = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1)
    notes = annotation_operations(plan.page, env, plan.blocks)

    def labels(cid):
        block = placed(plan, cid)
        return {op.text for op in notes if isinstance(op, TextOp) and block.y <= op.y <= block.y + block.h}

    assert "25" in labels("H101")
    assert "50" not in labels("H101")
    assert {"25", "50"} <= labels("TB01")
    out = tmp_path / "pdf"
    build_report(reference_report(), out, both=True)
    print_pdf = (out / "JarvisPLOT-Flow-Print.pdf").read_bytes()
    design_pdf = (out / "JarvisPLOT-Flow-Design.pdf").read_bytes()
    assert body_stream(print_pdf) == body_stream(design_pdf)
    marker = b"% BEGIN REPORT CONTENT"
    assert content_stream(print_pdf).split(marker, 1)[0] != content_stream(design_pdf).split(marker, 1)[0]


def test_a10_divider_caption_and_unicode(plan, tmp_path):
    divider = placed(plan, "D01")
    stroke = next(op for op in divider.measured.operations if op.y0 == op.y1)
    assert stroke.y0 == divider.measured.content_h / 2
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    card = root / "report-components" / "cards" / "divider.json"
    before = prepare(report)
    edit(card, lambda data: data["style"].__setitem__("color", "#123456"))
    colored = prepare(report)
    assert geometry(colored) == geometry(before)
    assert next(op for op in placed(colored, "D01").measured.operations if op.y0 == op.y1).color == "#123456"
    edit(card, lambda data: data["style"].__setitem__("height", 25))
    taller = prepare(report)
    assert placed(taller, "D01").h == 25
    assert placed(taller, "H202").y == placed(before, "H202").y + 5
    caption = root / "report-components" / "cards" / "caption.json"
    wide = prepare(report)
    edit(caption, lambda data: data["style"].__setitem__("right_inset", 60))
    narrow = prepare(report)
    assert len(placed(narrow, "CP01").measured.lines) > len(placed(wide, "CP01").measured.lines)
    from jarvisplot.report.render.pdf import render_pdf
    from pypdf import PdfReader
    from io import BytesIO

    sample = PdfReader(BytesIO(render_pdf(plan, design=False, title="unicode")))
    assert "−" in (sample.pages[0].extract_text() or "")


def test_a11_column_widths_and_invalid_spans(plan, tmp_path):
    assert (placed(plan, "FG01").w, placed(plan, "TB01").w) == (255, 255)
    assert placed(plan, "TB01").x == 258
    assert [placed(plan, cid).w for cid in ("H301", "H302", "H303")] == [169, 169, 169]
    assert (placed(plan, "H304").w, placed(plan, "EQ01").x, placed(plan, "EQ01").w) == (169, 172, 341)
    assert (placed(plan, "CL01").h, placed(plan, "CL02").h, placed(plan, "CL03").h) == (225, 185, 55)
    assert placed(plan, "CL03").y + placed(plan, "CL03").h == 682
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "CL01").__setitem__("children", find(data, "CL01")["children"] + [{"blocks": [{"cid": "PX01", "type": "paragraph", "text": "extra"}]}]))
    failed = _fail(lambda: prepare(report))
    assert "REPORT_COLUMN_SPAN" in codes(failed)
    assert any(item.cid == "CL01" for item in failed.diagnostics)
    fresh = tree(tmp_path / "spans")
    edit(fresh / "report-components" / "cards" / "columns.json", lambda data: data["style"].__setitem__("spans", [6, 5]))
    assert "REPORT_COLUMN_SPAN" in codes(_fail(lambda: prepare(fresh / "report-components" / "report.json")))
    nested = tree(tmp_path / "nested")
    single = nested / "report-components" / "cards" / "columns.single.json"
    save(single, {"schema": "jarvisplot.component-format/draft-1", "type": "columns", "style": {"spans": [6]}})
    quad = nested / "report-components" / "cards" / "columns.quad.json"
    save(quad, {"schema": "jarvisplot.component-format/draft-1", "type": "columns", "style": {"spans": [3, 3, 3, 3]}})
    catalog = nested / "report-components" / "catalog.json"
    edit(catalog, lambda data: data["cards"].update({"columns.single": "cards/columns.single.json", "columns.quad": "cards/columns.quad.json"}))
    source = nested / "report-components" / "report.json"

    def use_nested(data):
        data["blocks"] = [{
            "cid": "CL01", "type": "columns", "children": [
                {"blocks": [{"cid": "CL11", "type": "columns", "format": "columns.single", "children": [
                    {"blocks": [{"cid": "L01", "type": "label", "text": "NESTED"}]}
                ]}]},
                {"blocks": [{"cid": "P01", "type": "paragraph", "text": "The right column flows on its own."}]},
            ],
        }]

    edit(source, use_nested)
    nested_plan = prepare(source)
    assert placed(nested_plan, "CL11").w == 255
    assert placed(nested_plan, "P01").x == 258

    def use_quad(data):
        data["blocks"] = [{
            "cid": "CQ01", "type": "columns", "format": "columns.quad", "children": [
                {"blocks": [{"cid": f"L0{index}", "type": "label", "text": "COL"}]} for index in range(1, 5)
            ],
        }]

    edit(source, use_quad)
    assert "REPORT_GUIDE_TRACK" in codes(_fail(lambda: prepare(source)))


def test_a12_table_rules_and_cells(plan, tmp_path):
    table = placed(plan, "TB01")
    assert (table.w, table.h, table.measured.content_h) == (255, 60, 60)
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    card = root / "report-components" / "cards" / "table.json"
    before = prepare(report)
    edit(card, lambda data: data["style"]["body_rule"].__setitem__("color", "#010203"))
    after = prepare(report)
    assert geometry(after) == geometry(before)
    colors = {op.color for op in placed(after, "TB01").measured.operations if getattr(op, "color", None)}
    assert "#010203" in colors
    edit(report, lambda data: find(data, "TB01")["rows"][0].pop())
    assert "REPORT_TABLE_CELL" in codes(_fail(lambda: prepare(report)))
    fresh = tree(tmp_path / "header")
    source = fresh / "report-components" / "report.json"
    edit(source, lambda data: find(data, "TB01").__setitem__("header", ["THISHEADERISFARTOOLONGFORATWOCOLUMNFIELD", "Interval", "Width"]))
    failed = _fail(lambda: prepare(source))
    assert "REPORT_TABLE_CELL" in codes(failed)
    assert any(item.cid == "TB01" for item in failed.diagnostics)


def test_a13_figure_canvas_is_not_scaled(plan, tmp_path):
    figure = placed(plan, "FG01")
    assert (figure.w, figure.measured.content_h, figure.h) == (255, 195, 195)
    for cid in ("FG02", "FG03", "FG04"):
        block = placed(plan, cid)
        assert (block.w, block.measured.content_h, block.h) == (169, 129, 130)
    env = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1, full_frame=False)
    clips = [op for op in design_operations(plan.page, env, plan.blocks) if isinstance(op, ClipOp)]
    assert {round(op.h, 3) for op in clips} == {195, 129}
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "FG02").__setitem__("format", "figure"))
    failed = _fail(lambda: prepare(report))
    assert "REPORT_FIGURE_SPAN" in codes(failed)
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_FIGURE_SPAN")
    assert diagnostic.expected == 169
    assert diagnostic.actual == 255
    assert diagnostic.to_dict()["expected_width_pt"] == 169


def test_a14_full_plan_fits_the_content_area(plan):
    assert len({block.cid for block in plan.blocks}) == 29
    assert placed(plan, "CL01").y == 99
    assert placed(plan, "D01").y == 327
    assert placed(plan, "CL03").y + placed(plan, "CL03").h == 682
    assert all(0 <= block.x and block.x + block.w <= 513 + 1e-6 for block in plan.blocks)
    assert all(0 <= block.y and block.y + block.h <= 723 + 1e-6 for block in plan.blocks)


def test_a15_failures_keep_the_previous_build(tmp_path):
    out = tmp_path / "out"
    build_report(reference_report(), out)
    previous = (out / "JarvisPLOT-Flow-Print.pdf").read_bytes()
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "P01").__setitem__("cid", "H101"))
    assert "REPORT_DUPLICATE_CID" in codes(_fail(lambda: build_report(report, out)))
    assert (out / "JarvisPLOT-Flow-Print.pdf").read_bytes() == previous
    fresh = tree(tmp_path / "overflow")
    card = fresh / "report-components" / "cards" / "heading_1.json"
    edit(card, lambda data: data["style"].__setitem__("line_height", 800))
    assert "REPORT_PAGE_OVERFLOW" in codes(_fail(lambda: build_report(fresh / "report-components" / "report.json", out)))
    assert (out / "JarvisPLOT-Flow-Print.pdf").read_bytes() == previous


def test_a16_manual_pages_links_and_missing_primary(tmp_path):
    out = tmp_path / "manual"
    built = build_manual(reference_manual(), out, cid="H101")
    assert built["pages"] == 17
    from pypdf import PdfReader

    book = PdfReader(out / "JarvisPLOT-Component-Manual.pdf")
    assert len(book.pages) == 17
    alone = PdfReader(out / "JarvisPLOT-H101.pdf")
    assert len(alone.pages) == 1
    assert "H101" in (alone.pages[0].extract_text() or "")
    root = tree(tmp_path)
    spec = root / "component.manual.flow3.json"
    edit(spec, lambda data: data["plates"][1]["rows"].__setitem__(0, ["P01"]))
    assert "REPORT_MANUAL" in codes(_fail(lambda: build_manual(spec, out)))
    assert len(PdfReader(out / "JarvisPLOT-Component-Manual.pdf").pages) == 17


def test_a17_identity_survives_restyle_and_export_stays_offline(plan, tmp_path):
    out = tmp_path / "export"
    build_report(reference_report(), out)
    mapping = json.loads((out / "cid-map.json").read_text(encoding="utf-8"))
    notion = json.loads((out / "notion-plan.json").read_text(encoding="utf-8"))
    assert notion["format"] == "offline-plan"
    assert all(item["notion_block_id"] is None for item in mapping["components"].values())
    assert "HD01" not in mapping["components"]
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert [item["cid"] for item in layout].count("H101") == 1
    assert "HD01" not in {item["cid"] for item in layout}
    from PIL import Image

    from jarvisplot.report.render.png import FIGURE_PNG_SCALE

    for cid, width, height in (("FG01", 255, 195), ("FG02", 169, 129), ("FG03", 169, 129), ("FG04", 169, 129)):
        image = Image.open(out / "figures" / f"{cid}.png")
        assert image.size == (width * FIGURE_PNG_SCALE, height * FIGURE_PNG_SCALE)
        assert image.getcolors(maxcolors=2) != [(image.size[0] * image.size[1], image.getpixel((0, 0)))]
    design_only = tmp_path / "design-only"
    design_built = build_report(reference_report(), design_only, design=True)
    assert "JarvisPLOT-Flow-Print.pdf" not in design_built["outputs"]
    assert (design_only / "figures" / "FG01.png").is_file()
    assert not (design_only / "JarvisPLOT-Flow-Print.pdf").exists()
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("text", "A moved title"))
    edited = prepare(report)
    assert placed(edited, "H101").cid == "H101"
    assert placed(edited, "H101").measured.card.format_id == "heading_1"
    edit(report, lambda data: find(data, "P01").__setitem__("cid", "H101"))
    assert "REPORT_DUPLICATE_CID" in codes(_fail(lambda: prepare(report)))


def test_a18_package_resources_and_existing_commands(tmp_path):
    script = (
        "import sys\n"
        "from jarvisplot.client import main\n"
        "assert main(['-h']) == 0\n"
        "assert 'reportlab' not in sys.modules\n"
        "assert main(['man', '-h']) == 0\n"
        "assert 'reportlab' not in sys.modules\n"
        "assert main(['report', '-h']) == 0\n"
        "assert 'reportlab' not in sys.modules\n"
    )
    probe = tmp_path / "probe.py"
    probe.write_text(script, encoding="utf-8")
    subprocess.check_call([sys.executable, str(probe)], cwd=ROOT)
    from jarvisplot.cli import render_help

    assert "report" in render_help()
    out = tmp_path / "installed"
    built = build_report(reference_report(), out, both=True)
    assert "JarvisPLOT-Flow-Print.pdf" in built["outputs"]
    assert body_stream((out / "JarvisPLOT-Flow-Print.pdf").read_bytes()) == body_stream((out / "JarvisPLOT-Flow-Design.pdf").read_bytes())
    separate = tree(tmp_path / "outside")
    again = tmp_path / "outside-out"
    build_report(separate / "report-components" / "report.json", again)
    assert (again / "layout.json").is_file()


def test_a19_page_catalogs_bindings_and_sheet_addresses(tmp_path):
    info = inspect_report(reference_report())
    assert len(info["page"]) == 17
    addresses = {item["address"] for item in info["occurrences"]}
    assert "sheet 1 / HD01" in addresses
    assert any(item.startswith("sheet 2 / HD01") for item in info["repeated_sheet"])
    assert {item.split(" / ", 1)[1] for item in addresses} == {item.split(" / ", 1)[1] for item in info["repeated_sheet"]}
    root = tree(tmp_path)
    frame = root / "a4-frame.json"
    edit(frame, lambda data: data.__setitem__("components", "page-components/alternate.json"))
    report = root / "report-components" / "report.json"
    alternate = prepare(report)
    assert len(alternate.page.nodes) == 17
    icon = next(node for node in alternate.page.nodes.values() if node.identity.cid == "IC01")
    assert (icon.card.style.width, icon.card.style.height) == (30, 30)
    header = root / "page-components" / "header.json"
    edit(header, lambda data: data["style"]["children"][1].__setitem__("text", "{not_a_binding}"))
    assert "REPORT_PAGE_BINDING" in codes(_fail(lambda: prepare(report)))
    fresh = tree(tmp_path / "dup")
    edit(fresh / "page-components" / "header.json", lambda data: data["style"]["children"].append(dict(data["style"]["children"][0])))
    assert "REPORT_PAGE_CID" in codes(_fail(lambda: prepare(fresh / "report-components" / "report.json")))
    child = tree(tmp_path / "child")
    edit(child / "page-components" / "header.json", lambda data: data["style"]["children"][0].__setitem__("format", "column"))
    assert "REPORT_PAGE_CID" in codes(_fail(lambda: prepare(child / "report-components" / "report.json")))


def test_a20_icon_size_does_not_move_the_body(plan, tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    icon = root / "page-components" / "icon.json"
    before = prepare(report)
    edit(icon, lambda data: data["style"].update(width=30, height=30))
    after = prepare(report)
    assert geometry(after) == geometry(before) == geometry(plan)
    header = root / "page-components" / "header.json"
    edit(header, lambda data: data["style"]["children"][1].update(column=1, dx=0, dy=0))
    assert "REPORT_PAGE_COLLISION" in codes(_fail(lambda: prepare(report)))
    huge = tree(tmp_path / "huge")
    edit(huge / "page-components" / "icon.json", lambda data: data["style"].update(width=400, height=80))
    assert codes(_fail(lambda: prepare(huge / "report-components" / "report.json"))) & {"REPORT_PAGE_BOUNDS", "REPORT_PAGE_COLLISION"}


def test_a21_private_field_card_and_hidden_field(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    before = prepare(report)
    private = root / "page-components" / "field.fi06.json"
    save(private, load(root / "page-components" / "field.json"))
    edit(private, lambda data: data["style"]["label"].__setitem__("color", "#010101"))
    catalog = root / "page-components" / "catalog.json"
    edit(catalog, lambda data: data["formats"].__setitem__("field_fi06", "field.fi06.json"))
    footer = root / "page-components" / "footer.json"

    def retarget(data):
        for child in data["style"]["children"]:
            if child["cid"] == "FI06":
                child["format"] = "field_fi06"
            if child["cid"] == "FI01":
                child["visible"] = False

    edit(footer, retarget)
    after = prepare(report)
    assert geometry(after) == geometry(before)
    info = inspect_report(report)
    fields = {item["cid"]: item for item in info["page"]}
    assert fields["FI06"]["format_id"] == "field_fi06"
    assert fields["FI01"]["visible"] is False
    assert fields["FI02"]["format_id"] == "field"
    hidden = {item["cid"]: item["visible"] for item in info["occurrences"]}
    assert hidden["FI01"] is False


def test_a22_one_column_mark_leaves_the_others(tmp_path):
    out = tmp_path / "print"
    build_report(reference_report(), out)
    original = (out / "JarvisPLOT-Flow-Print.pdf").read_bytes()
    root = tree(tmp_path)
    column = root / "page-components" / "column.json"

    def mark(data):
        data["style"]["marks"] = {"1": {"index": {"color": "#CF146E"}, "dimension": {"color": "#CF146E", "stroke": 1.1}}}

    edit(column, mark)
    report = root / "report-components" / "report.json"
    edited = prepare(report)
    env = make_env(edited.page, edited.frame, edited.fonts, edited.ruler, 1, 1)
    texts = [op for op in edited.page.roots["column_ruler"].compose(env).operations if isinstance(op, TextOp)]
    assert any(op.text == "C01" and op.color == "#CF146E" for op in texts)
    assert any(op.text == "C02" and op.color != "#CF146E" for op in texts)
    row = [op for op in edited.page.roots["row_ruler"].compose(env).operations if isinstance(op, TextOp) and op.text == "R01"]
    assert row and all(op.color != "#CF146E" for op in row)
    build_report(report, out)
    assert (out / "JarvisPLOT-Flow-Print.pdf").read_bytes() == original


def test_a23_guides_follow_the_view(plan, tmp_path):
    flow = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1, full_frame=False)
    fixed = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1, full_frame=True)
    flow_ops = design_operations(plan.page, flow, plan.blocks)
    fixed_ops = design_operations(plan.page, fixed, ())
    assert any(isinstance(op, ClipOp) and op.h == 129 for op in flow_ops)
    assert not any(isinstance(op, ClipOp) and abs(op.h - 723) < 1 for op in flow_ops)
    assert any(isinstance(op, ClipOp) and abs(op.h - 723) < 1 for op in fixed_ops)
    out = tmp_path / "modes"
    build_report(reference_report(), out, both=True)
    print_text = _text(out / "JarvisPLOT-Flow-Print.pdf")
    design_text = _text(out / "JarvisPLOT-Flow-Design.pdf")
    assert "C01" not in print_text
    assert "C01" in design_text
    assert "R01" not in print_text
    frame = tmp_path / "frame"
    build_frame(reference_frame(), frame)
    assert "R01" in _text(frame / "JarvisPLOT-Design-Frame-A4.pdf")
    example = tmp_path / "example"
    build_frame(reference_example(), example)
    assert "Figure widths on A4" in _text(example / "JarvisPLOT-Fixed-Report.pdf")


def test_a24_alternate_catalog_keeps_the_body(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    before = prepare(report)
    edit(root / "a4-frame.json", lambda data: data.__setitem__("components", "page-components/alternate.json"))
    after = prepare(report)
    assert geometry(after) == geometry(before)
    out = tmp_path / "body"
    build_report(report, out)
    exported = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert "IC01" not in {item["cid"] for item in exported}
    assert "HD01" not in (out / "report.md").read_text(encoding="utf-8")
    proof = tmp_path / "proof"
    built = build_proof(proof)
    assert built["pages"] == 2
    from pypdf import PdfReader

    book = PdfReader(proof / "JarvisPLOT-Page-Components.pdf")
    assert "25 × 25" in (book.pages[0].extract_text() or "")
    assert "30 × 30" in (book.pages[1].extract_text() or "")


def test_cli_json_validate_and_usage(tmp_path, capsys):
    from jarvisplot.client import main

    assert main(["report", "validate", str(reference_report()), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["command"] == "report validate"
    assert payload["api_version"] == 1
    assert payload["data"]["blocks"] == 29
    assert main(["report", "validate", str(tmp_path / "missing.json"), "--json"]) == 2
    failed = json.loads(capsys.readouterr().out)
    assert failed["ok"] is False
    assert failed["error"]["hint"]
    assert failed["diagnostics"]
    assert main(["report", "--not-a-flag", "--json"]) == 2


def _text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
