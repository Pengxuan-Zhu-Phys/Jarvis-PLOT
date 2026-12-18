"""Acceptance tests A25–A60 for the shared layout contract.

Each case names the review finding it locks. The helpers edit copies of
the packaged fixtures. The approved cards stay unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from jarvisplot.report.api import (
    build_frame,
    build_manual,
    build_report,
    inspect_report,
    prepare,
    reference_manual,
    reference_report,
    validate_report,
)
from jarvisplot.report.boxes import Box, _line_bounds, measure_ink, overlaps, stroke_hits_box
from jarvisplot.report.diagnostics import ReportFailure
from jarvisplot.report.ops import AlphaOp, CircleOp, ClipOp, LineOp, PathOp, RectOp, TextOp
from jarvisplot.report.page_layout import make_env
from jarvisplot.report.render.guides import annotation_operations
from jarvisplot.report.render.pdf import render_pdf
from jarvisplot.report.validate import LayoutValidator, stroke_collision

_SUPPORT = Path(__file__).with_name("report_support.py")
_spec = importlib.util.spec_from_file_location("jarvisplot_report_support", _SUPPORT)
_support = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_support)
codes = _support.codes
edit = _support.edit
find = _support.find
geometry = _support.geometry
load = _support.load
placed = _support.placed
save = _support.save
tree = _support.tree

ROOT = Path(__file__).resolve().parents[1]
MATH = "Constraints on \U0001D6FC and \U0001D6FD at 10\u207b\u00b3"
MISSING = {"U+1D6FC", "U+1D6FD", "U+207B"}


def _fail(func):
    with pytest.raises(ReportFailure) as caught:
        func()
    return caught.value


def _swap(blocks, cid, block):
    return tuple(block if item.cid == cid else item for item in blocks)


@pytest.fixture(scope="module")
def plan():
    return prepare(reference_report())


def test_a25_short_and_narrow_figures_fail_before_paint(plan, tmp_path):
    figure = placed(plan, "FG02")
    assert (figure.measured.content_h, figure.h) == (129, 130)
    root = tree(tmp_path)
    card = root / "report-components" / "cards" / "figure.contour.json"
    edit(card, lambda data: data["style"].__setitem__("cells_high", 12))
    failed = _fail(lambda: prepare(root / "report-components" / "report.json"))
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_INK_OVERFLOW" and item.cid == "FG02")
    assert diagnostic.expected["max_height_pt"] == 63
    assert diagnostic.actual["min_height_pt"] > 63
    assert diagnostic.card_pointer == "/style/cells_high"
    assert Path(diagnostic.source).name == "figure.contour.json"
    assert diagnostic.expected["max_height_pt"] != 65

    narrow = tree(tmp_path / "narrow")
    save(narrow / "report-components" / "cards" / "figure.narrow.json", {
        "schema": "jarvisplot.component-format/draft-1",
        "type": "figure",
        "style": {"span": 2, "cells_high": 24},
    })
    save(narrow / "report-components" / "cards" / "columns.narrow.json", {
        "schema": "jarvisplot.component-format/draft-1",
        "type": "columns",
        "style": {"spans": [2, 10]},
    })
    catalog = narrow / "report-components" / "catalog.json"
    edit(catalog, lambda data: data["cards"].update({
        "figure.narrow": "cards/figure.narrow.json",
        "columns.narrow": "cards/columns.narrow.json",
    }))
    source = narrow / "report-components" / "report.json"

    def use_narrow(data):
        data["blocks"] = [{
            "cid": "CL01",
            "type": "columns",
            "format": "columns.narrow",
            "children": [
                {"blocks": [{"cid": "FG02", "type": "figure", "source": "negative", "format": "figure.narrow"}]},
                {"blocks": [{"cid": "P01", "type": "paragraph", "text": "The wide column stays inside the page."}]},
            ],
        }]

    edit(source, use_narrow)
    width_failed = _fail(lambda: prepare(source))
    width = next(item for item in width_failed.diagnostics if item.cid == "FG02" and item.card_pointer == "/style/span")
    assert width.code == "REPORT_INK_OVERFLOW"
    assert width.expected["max_width_pt"] == 83
    assert width.actual["x_pt"] < -1e-6 or width.actual["x_pt"] + width.actual["width_pt"] > 83


def test_a26_short_leading_and_short_rows_are_rejected(plan, tmp_path):
    assert placed(plan, "H101").h == 45
    assert placed(plan, "P01").y == 66
    root = tree(tmp_path)
    card = root / "report-components" / "cards" / "heading_1.json"
    # Exercise a short line with a valid offset, independently of the default inset.
    edit(card, lambda data: data["style"].update(line_height=10, offset=[0, 0]))
    failed = _fail(lambda: prepare(root / "report-components" / "report.json"))
    assert "REPORT_INK_OVERFLOW" in codes(failed)
    assert any(item.cid == "H101" and item.role == "heading" for item in failed.diagnostics)
    edit(card, lambda data: data["style"].__setitem__("line_height", 50))
    assert placed(prepare(root / "report-components" / "report.json"), "P01").y == 71
    edit(card, lambda data: data["style"].__setitem__("line_height", 45))
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("format", "heading_1.compact"))
    assert placed(prepare(report), "P01").y == 61

    fresh = tree(tmp_path / "table")
    edit(fresh / "report-components" / "cards" / "table.json", lambda data: data["style"].__setitem__("line_height", 6))
    table_failed = _fail(lambda: prepare(fresh / "report-components" / "report.json"))
    assert any(item.code == "REPORT_INK_OVERFLOW" and item.cid == "TB01" for item in table_failed.diagnostics)


def test_a27_publication_rolls_back_every_replacement(tmp_path, monkeypatch):
    from jarvisplot.report.export import publish_bytes

    out = tmp_path / "out"
    out.mkdir()
    first = out / "one.bin"
    second = out / "two.bin"
    extra = out / "figures" / "three.bin"
    unrelated = out / "unrelated.txt"
    first.write_bytes(b"old-one")
    second.write_bytes(b"old-two")
    unrelated.write_bytes(b"leave-me")
    real = os.replace

    def fail_at(target: Path):
        state = {"used": False}

        def wrapped(src, dst):
            if Path(dst) == target and not state["used"]:
                state["used"] = True
                raise OSError("injected")
            return real(src, dst)

        return wrapped

    payloads = {
        first: b"new-one",
        second: b"new-two",
        extra: b"new-three",
    }
    for target in (first, second, extra):
        first.write_bytes(b"old-one")
        second.write_bytes(b"old-two")
        if extra.exists():
            extra.unlink()
        monkeypatch.setattr(os, "replace", fail_at(target))
        with pytest.raises(OSError, match="injected"):
            publish_bytes(dict(payloads))
        monkeypatch.setattr(os, "replace", real)
        assert first.read_bytes() == b"old-one"
        assert second.read_bytes() == b"old-two"
        assert not extra.exists()
        assert unrelated.read_bytes() == b"leave-me"
        assert not list(out.rglob("*.tmp"))

    publish_bytes(dict(payloads))
    assert first.read_bytes() == b"new-one"
    assert extra.read_bytes() == b"new-three"

    left = {out / "one.bin": b"A" * 16 + b"-1", out / "two.bin": b"A" * 16 + b"-2", extra: b"A" * 16 + b"-3"}
    right = {out / "one.bin": b"B" * 16 + b"-1", out / "two.bin": b"B" * 16 + b"-2", extra: b"B" * 16 + b"-3"}
    errors: list[BaseException] = []

    def run(files):
        try:
            publish_bytes(files)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(left,)), threading.Thread(target=run, args=(right,))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    tokens = {path.read_bytes()[:16] for path in (out / "one.bin", out / "two.bin", extra)}
    assert tokens in ({b"A" * 16}, {b"B" * 16})
    assert unrelated.read_bytes() == b"leave-me"


def test_a28_missing_glyphs_and_explicit_fallback(plan, tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "P01").__setitem__("text", MATH))
    failed = _fail(lambda: prepare(report))
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_GLYPH_MISSING")
    assert diagnostic.cid == "P01"
    reported = set(diagnostic.expected)
    assert MISSING <= reported
    assert Path(plan.fonts.face("Body").path).name in diagnostic.message

    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    from jarvisplot.report.fonts import load_font_book, search_directories

    pen = TTGlyphPen(None)
    pen.moveTo((80, 0))
    pen.lineTo((420, 0))
    pen.lineTo((420, 700))
    pen.lineTo((80, 700))
    pen.closePath()
    glyph = pen.glyph()
    order = [".notdef", "A", "alpha", "beta", "minus"]
    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap({0x41: "A", 0x1D6FC: "alpha", 0x1D6FD: "beta", 0x207B: "minus"})
    builder.setupGlyf({name: glyph for name in order})
    builder.setupHorizontalMetrics({name: (500, 80) for name in order})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": "Covered", "styleName": "Regular"})
    builder.setupOS2()
    builder.setupPost()
    covered = tmp_path / "Covered.ttf"
    builder.save(covered)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps({
        "schema": "jarvisplot.report-fonts/draft-1",
        "faces": {face.alias: Path(face.path).name for face in plan.fonts.faces},
        "fallbacks": {"Body": "Covered.ttf"},
    }), encoding="utf-8")
    book = load_font_book(search=search_directories(tmp_path), card=card)
    runs = book.runs(MATH, "Body")
    primary = book.face("Body").registered
    assert any(fragment.startswith("Constraints") and registered == primary for fragment, registered in runs)
    assert any(
        registered != primary and any(char in fragment for char in "\U0001D6FC\U0001D6FD\u207b")
        for fragment, registered in runs
    )
    from reportlab.pdfgen.canvas import Canvas

    from jarvisplot.report.render.pdf import paint_operations

    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(400, 40), invariant=True, pageCompression=0)
    cursor = 0.0
    operations = []
    for fragment, registered in runs:
        name = None if registered == primary else registered
        operations.append(TextOp(cursor, 8, fragment, "Body", 12, "#132349", role="paragraph", registered=name))
        cursor += book.width(fragment, "Body", 12, registered=registered)
    paint_operations(pdf, book, tuple(operations))
    pdf.save()
    from pypdf import PdfReader

    resources = PdfReader(BytesIO(buffer.getvalue())).pages[0]["/Resources"]["/Font"]
    embedded = " ".join(str(item.get("/BaseFont", "")) for item in resources.values())
    assert "Covered" in embedded
    from fontTools.ttLib import TTFont
    with TTFont(book.face("Body").path) as font:
        assert font["name"].getDebugName(6) in embedded
    assert [operation.registered for operation in operations] == [None if registered == primary else registered for _fragment, registered in runs]


def test_a29_icon_and_dimension_name_both_owners(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(root / "page-components" / "icon.json", lambda data: data["style"].update(width=40, height=40))
    failed = _fail(lambda: prepare(report))
    collision = next(item for item in failed.diagnostics if item.code == "REPORT_PAGE_COLLISION")
    assert "IC01" in collision.message and "CR01" in collision.message
    assert prepare(report, targets=("print",)).blocks
    out = tmp_path / "print"
    built = build_report(report, out, design=False)
    assert "JarvisPLOT-Flow-Print.pdf" in built["outputs"]
    assert "JarvisPLOT-Flow-Design.pdf" not in built["outputs"]

    shifted = tree(tmp_path / "shift")
    source = shifted / "report-components" / "report.json"
    edit(shifted / "page-components" / "column.json", lambda data: data["style"]["side_offsets"].__setitem__("top", -38))
    dimension = _fail(lambda: prepare(source))
    messages = [item.message for item in dimension.diagnostics if item.code == "REPORT_PAGE_COLLISION"]
    assert any("HT02" in message and "dimension" in message for message in messages)
    assert prepare(source, targets=("print",)).blocks


def test_a30_legend_heading_color_follows_the_card(plan, tmp_path):
    env = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1)
    lane_ops = [op for op in annotation_operations(plan.page, env, plan.blocks) if isinstance(op, TextOp)]
    captions = {"FULL / FIRST", "MIDDLE", "LAST", "COLUMN GROUP"}
    lane_colors = {op.text: op.color for op in lane_ops if op.text in captions}
    assert len(set(lane_colors.values())) == 4
    title = next(op for op in lane_ops if op.text.startswith("CID"))
    assert title.color == "#18247C"
    root = tree(tmp_path)
    edit(root / "page-components" / "height.json", lambda data: data["style"]["legend"]["heading"].__setitem__("color", "#FF0000"))
    edited = prepare(root / "report-components" / "report.json")
    assert geometry(edited) == geometry(plan)
    env = make_env(edited.page, edited.frame, edited.fonts, edited.ruler, 1, 1)
    red_ops = [op for op in annotation_operations(edited.page, env, edited.blocks) if isinstance(op, TextOp)]
    red_captions = {op.text: op.color for op in red_ops if op.text in captions}
    assert set(red_captions.values()) == {"#FF0000"}
    assert next(op.color for op in red_ops if op.text.startswith("CID")) == "#18247C"


def _quad(tmp_path: Path) -> Path:
    root = tree(tmp_path)
    save(root / "report-components" / "cards" / "columns.quad.json", {
        "schema": "jarvisplot.component-format/draft-1",
        "type": "columns",
        "style": {"spans": [3, 3, 3, 3]},
    })
    edit(root / "report-components" / "catalog.json", lambda data: data["cards"].__setitem__("columns.quad", "cards/columns.quad.json"))
    source = root / "report-components" / "report.json"

    def use_quad(data):
        data["blocks"] = [{
            "cid": "CQ01",
            "type": "columns",
            "format": "columns.quad",
            "children": [
                {"blocks": [{"cid": f"L0{index}", "type": "label", "text": "COL"}]} for index in range(1, 5)
            ],
        }]

    edit(source, use_quad)
    return source


def test_a31_print_allows_four_columns_when_design_needs_five_tracks(tmp_path):
    source = _quad(tmp_path)
    printed = prepare(source, targets=("print",))
    assert {block.cid for block in printed.blocks} == {"CQ01", "L01", "L02", "L03", "L04"}
    failed = _fail(lambda: prepare(source))
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_GUIDE_TRACK")
    assert diagnostic.actual["required_tracks"] == 5
    assert diagnostic.actual["available_tracks"] == 4
    out = tmp_path / "kept"
    build_report(reference_report(), out)
    previous = (out / "JarvisPLOT-Flow-Print.pdf").read_bytes()
    (out / "unrelated.txt").write_text("stay", encoding="utf-8")
    assert "REPORT_GUIDE_TRACK" in codes(_fail(lambda: build_report(source, out, both=True)))
    assert (out / "JarvisPLOT-Flow-Print.pdf").read_bytes() == previous
    assert not (out / "JarvisPLOT-Flow-Design.pdf").exists()
    assert (out / "unrelated.txt").read_text(encoding="utf-8") == "stay"
    design_only = tmp_path / "design"
    assert "REPORT_GUIDE_TRACK" in codes(_fail(lambda: build_report(source, design_only, design=True)))
    assert not design_only.exists() or not any(design_only.rglob("*.pdf"))
    printed_out = tmp_path / "print"
    assert "JarvisPLOT-Flow-Print.pdf" in build_report(source, printed_out, design=False)["outputs"]


def test_a32_text_only_manual_and_bounded_excerpts(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: data.__setitem__("blocks", [{
        "cid": "H101",
        "type": "heading_1",
        "text": "Only a heading",
    }]))
    spec = root / "one-manual.json"
    save(spec, {
        "report": "report-components/report.json",
        "plates": [{
            "name": "Heading 1",
            "role": "Report title",
            "rows": [["H101"]],
            "note": "A manual can describe text without a figure.",
            "check": "The cover does not invent a hero.",
        }],
    })
    out = tmp_path / "one"
    built = build_manual(spec, out, cid="H101")
    assert built["pages"] == 4
    from pypdf import PdfReader

    assert len(PdfReader(out / "JarvisPLOT-Component-Manual.pdf").pages) == 4
    assert "H101" in (PdfReader(out / "JarvisPLOT-H101.pdf").pages[0].extract_text() or "")

    reference = tmp_path / "reference"
    assert build_manual(reference_manual(), reference)["pages"] == 17
    import fitz

    book = fitz.open(reference / "JarvisPLOT-Component-Manual.pdf")
    try:
        for number in (2, 9):
            page = book[number]
            pale = []
            for drawing in page.get_drawings():
                fill = drawing.get("fill")
                if not fill:
                    continue
                red, green, blue = fill[:3]
                if abs(red - 241 / 255) < 0.02 and abs(green - 245 / 255) < 0.02 and abs(blue - 252 / 255) < 0.02:
                    pale.append(fitz.Rect(drawing["rect"]))
            assert pale
            text = page.get_text()
            if text.count("{") > text.count("}"):
                assert "\u2026" in text
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        if "{" not in span["text"] and "}" not in span["text"]:
                            continue
                        box = fitz.Rect(span["bbox"])
                        # A brace elsewhere on the page can share a panel's x range.
                        # Own the span only when it also meets that panel in y, then
                        # require the glyph box to stay inside the pale fill.
                        owners = [
                            rect for rect in pale
                            if rect.x0 - 2 <= box.x0 and box.x1 <= rect.x1 + 2
                            and box.y1 >= rect.y0 - 1 and box.y0 <= rect.y1 + 1
                        ]
                        if not owners:
                            continue
                        assert any(rect.y0 - 1 <= box.y0 and box.y1 <= rect.y1 + 1 for rect in owners)
    finally:
        book.close()


def test_a33_sdist_contains_the_helper_and_the_wheel_renders(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    subprocess.check_call(
        [sys.executable, "-c", "from setuptools.build_meta import build_sdist; build_sdist(r'%s')" % dist],
        cwd=ROOT,
    )
    archive = next(dist.glob("*.tar.gz"))
    subprocess.check_call(
        [sys.executable, "tools/check_release.py", "--sdist", str(archive)], cwd=ROOT
    )
    extracted = tmp_path / "src"
    import tarfile

    with tarfile.open(archive) as package:
        package.extractall(extracted)
    root = next(extracted.iterdir())
    assert (root / "tests" / "report_support.py").is_file()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    subprocess.check_call(
        [sys.executable, "-m", "pytest", "--collect-only", "tests/test_report_system.py", "tests/test_report_validation.py"],
        cwd=root,
        env=env,
    )
    wheels = tmp_path / "wheels"
    subprocess.check_call(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(wheels), str(archive)],
        cwd=tmp_path,
    )
    wheel = next(wheels.glob("*.whl"))
    venv = tmp_path / "venv"
    subprocess.check_call([sys.executable, "-m", "venv", "--system-site-packages", str(venv)])
    pip = venv / "bin" / "pip"
    python = venv / "bin" / "python"
    subprocess.check_call([str(pip), "install", "--no-deps", str(wheel)])
    script = tmp_path / "render.py"
    script.write_text(
        "from pathlib import Path\n"
        "import tempfile\n"
        "from jarvisplot.report.api import build_report, reference_report\n"
        "out = Path(tempfile.mkdtemp())\n"
        "built = build_report(reference_report(), out, both=True)\n"
        "assert 'JarvisPLOT-Flow-Print.pdf' in built['outputs']\n"
        "assert 'JarvisPLOT-Flow-Design.pdf' in built['outputs']\n"
        "assert (out / 'JarvisPLOT-Flow-Print.pdf').stat().st_size > 1000\n",
        encoding="utf-8",
    )
    subprocess.check_call([str(python), str(script)])


def test_a34_fira_configuration_does_not_replace_default_sans(plan, tmp_path):
    from jarvisplot.report.fonts import load_font_book
    from jarvisplot.report.resources import fixture_root

    fira = tmp_path / "fira"
    fira.mkdir()
    for alias in ("Reg", "Semi"):
        source = Path(plan.fonts.face(alias).path)
        (fira / source.name).write_bytes(source.read_bytes())
    book = load_font_book(search=(fira,), card=fixture_root() / "fonts.json")
    body = Path(book.face("Body").path)
    title = Path(book.face("Title").path)
    assert body.name in {"Arial.ttf", "LiberationSans-Regular.ttf"}
    assert title.name in {"Arial Bold.ttf", "LiberationSans-Bold.ttf"}
    assert body.parent != fira and title.parent != fira
    legacy = tmp_path / "legacy-fonts.json"
    legacy.write_text(json.dumps({
        "schema": "jarvisplot.report-fonts/draft-1",
        "faces": {
            "Title": "Arial Bold.ttf", "Body": "Arial.ttf",
            "Semi": "FiraCode-SemiBold.ttf", "Reg": "FiraCode-Regular.ttf",
        },
        "alternatives": {
            "Arial Bold.ttf": "LiberationSans-Bold.ttf",
            "Arial.ttf": "LiberationSans-Regular.ttf",
        },
    }), encoding="utf-8")
    missing = _fail(lambda: load_font_book(search=(fira,), card=legacy))
    assert "REPORT_FONT_MISSING" in codes(missing)
    assert any("Arial.ttf" in item.message and "LiberationSans-Regular.ttf" in item.message
               for item in missing.diagnostics)
    assert any("Arial Bold.ttf" in item.message and "LiberationSans-Bold.ttf" in item.message
               for item in missing.diagnostics)
    book = load_font_book(search=(fira,), card=fixture_root() / "fonts-fira.json")
    assert {Path(face.path).name for face in book.faces} == {"FiraCode-Regular.ttf", "FiraCode-SemiBold.ttf"}
    assert all(Path(face.path).parent == fira for face in book.faces)


def test_font_alternatives_are_opt_in_and_primary_files_take_precedence(plan, tmp_path):
    from jarvisplot.report.fonts import load_font_book

    primary = Path(plan.fonts.face("Body").path)
    alternative = Path(plan.fonts.face("Reg").path)
    card = tmp_path / "fonts.json"
    data = {
        "schema": "jarvisplot.report-fonts/draft-1",
        "faces": {face.alias: Path(face.path).name for face in plan.fonts.faces},
        "alternatives": {primary.name: alternative.name},
    }
    save(card, data)
    assert Path(load_font_book(card=card).face("Body").path) == primary

    data["faces"]["Body"] = "Absent.ttf"
    data["alternatives"] = {"Absent.ttf": alternative.name}
    save(card, data)
    assert Path(load_font_book(card=card).face("Body").path) == alternative

    data["alternatives"]["Absent.ttf"] = "../invalid.ttf"
    save(card, data)
    assert "REPORT_INVALID_FIELD" in codes(_fail(lambda: load_font_book(card=card)))

    del data["alternatives"]
    data["fallbacks"] = {"Body": alternative.name}
    save(card, data)
    assert "REPORT_FONT_MISSING" in codes(_fail(lambda: load_font_book(card=card)))


def test_a35_figure_pngs_match_the_content_canvas(tmp_path):
    from PIL import Image

    out = tmp_path / "png"
    build_report(reference_report(), out)
    assert Image.open(out / "figures" / "FG01.png").size == (1020, 780)
    for cid in ("FG02", "FG03", "FG04"):
        assert Image.open(out / "figures" / f"{cid}.png").size == (676, 516)
    design = tmp_path / "design"
    built = build_report(reference_report(), design, design=True)
    assert "JarvisPLOT-Flow-Print.pdf" not in built["outputs"]
    assert Image.open(design / "figures" / "FG01.png").size == (1020, 780)


def test_a36_padding_is_not_a_place_to_draw(plan):
    caption = placed(plan, "CP01")
    figure = placed(plan, "FG02")
    assert (caption.measured.content_h, caption.h) == (24, 25)
    assert (figure.measured.content_h, figure.h) == (129, 130)
    from jarvisplot.report.export import layout_records

    records = {item["cid"]: item for item in layout_records(plan.blocks, plan.fonts)}
    assert records["CP01"]["allocation"]["h"] == 25
    assert records["CP01"]["content"]["h"] == 24
    assert records["CP01"]["space"] == "body"
    assert records["FG02"]["content"]["h"] == 129
    assert records["FG02"]["allocation"]["h"] == 130
    assert records["CL01"]["ink"] is not None
    spacer = replace(caption, measured=replace(caption.measured, operations=()))
    assert layout_records((spacer,), plan.fonts)[0]["ink"] is None
    marked = replace(caption, measured=replace(
        caption.measured,
        operations=caption.measured.operations + (LineOp(4, 24.25, 40, 24.25, "#132349", 0.4),),
    ))
    diagnostics = LayoutValidator().check_body(_swap(plan.blocks, "CP01", marked), plan.fonts, plan.report_id)
    assert any(item.code == "REPORT_INK_OVERFLOW" and item.cid == "CP01" for item in diagnostics)


def test_a37_bounds_cover_paint_and_clips_cannot_hide_labels(plan):
    fonts = plan.fonts
    line = _line_bounds(0, 0, 10, 0, 2)
    assert (line.x, line.w, round(line.y, 6), line.h) == (0, 10, -1, 2)
    circle = measure_ink((CircleOp(0, 0, 5, None, "#000", 2, role="mark"),), fonts)[0][0]
    assert circle.raw.w == 12
    from jarvisplot.report.boxes import _miter_spikes

    sharp = ((0.0, 0.0), (20.0, 0.0), (0.0, 2.0))
    path = PathOp(sharp, "#000", 2, close=False, role="mark")
    path_box = measure_ink((path,), fonts)[0][0].raw
    spike = _miter_spikes(sharp, 2, False, 10)[0]
    assert path_box.x - 1e-6 <= spike.x <= path_box.right + 1e-6
    assert path_box.y - 1e-6 <= spike.y <= path_box.bottom + 1e-6
    assert _miter_spikes(((0.0, 0.0), (10.0, 0.0), (20.0, 0.0)), 2, False, 10) == []
    # Both Arial and Liberation Sans give lowercase j a negative left bearing.
    glyph = measure_ink((TextOp(0, 0, "j", "Body", 8.8, "#000", role="caption"),), fonts)[0][0]
    assert glyph.raw.x < 0
    hidden = measure_ink((AlphaOp(0, (TextOp(0, 0, "Q", "Body", 10, "#000", role="paragraph"),)),), fonts)[0][0]
    assert hidden.visible is None and hidden.concealed and hidden.raw.h > 0
    nested = ClipOp(0, 0, 8, 8, (LineOp(-10, 4, 30, 4, "#000", 1, role="series"),), role="viewport")
    visible = measure_ink((nested,), fonts)[0][0]
    assert visible.raw.x < 0 and visible.visible is not None and visible.visible.x >= -1e-6
    unknown = measure_ink((object(),), fonts)
    assert unknown[2] == "REPORT_UNKNOWN_GEOMETRY"

    figure = placed(plan, "FG02")
    curve = ClipOp(0, 0, figure.w, figure.measured.content_h, (LineOp(-8, 20, figure.w + 8, 20, "#000", 1, role="series"),), role="viewport")
    allowed = replace(figure, measured=replace(figure.measured, operations=(curve,)))
    assert not any(
        item.cid == "FG02" and item.code == "REPORT_INK_OVERFLOW"
        for item in LayoutValidator().check_body(_swap(plan.blocks, "FG02", allowed), fonts, plan.report_id)
    )
    label = TextOp(0, figure.measured.content_h + 4, "Outside", "Body", 10, "#000", role="label")
    protected = ClipOp(0, 0, figure.w, figure.measured.content_h, (label,), role="protect")
    escaped = replace(figure, measured=replace(figure.measured, operations=(protected,)))
    rejected = LayoutValidator().check_body(_swap(plan.blocks, "FG02", escaped), fonts, plan.report_id)
    assert any(item.code == "REPORT_INK_OVERFLOW" and item.cid == "FG02" for item in rejected)
    opaque = AlphaOp(0, (TextOp(0, figure.measured.content_h + 4, "Outside", "Body", 10, "#000", role="label"),))
    faded = replace(figure, measured=replace(figure.measured, operations=(opaque,)))
    faded_diagnostics = LayoutValidator().check_body(_swap(plan.blocks, "FG02", faded), fonts, plan.report_id)
    assert any(item.code == "REPORT_INK_OVERFLOW" and item.cid == "FG02" for item in faded_diagnostics)


def test_a38_samples_edges_underlay_and_real_strokes(plan, tmp_path):
    right = placed(plan, "EQ01")
    touching = replace(right, x=placed(plan, "H304").x + placed(plan, "H304").w)
    quiet = LayoutValidator().check_body(_swap(plan.blocks, "EQ01", touching), plan.fonts, plan.report_id)
    assert not any(item.code == "REPORT_PAGE_COLLISION" for item in quiet)
    crossing = replace(right, x=touching.x - 0.2)
    hit = LayoutValidator().check_body(_swap(plan.blocks, "EQ01", crossing), plan.fonts, plan.report_id)
    collision = next(item for item in hit if item.code == "REPORT_PAGE_COLLISION" and {item.cid, item.peer} & {"EQ01"})
    assert collision.cid != collision.peer
    assert "EQ01" in collision.message

    env = make_env(plan.page, plan.frame, plan.fonts, plan.ruler, 1, 1)
    grid = plan.page.roots["page_grid"].compose(env, ((0, 0, 255, 195),))
    assert grid.boxes == ()

    label = Box(0, 0, 10, 10)
    miss = (9, 11, 11, 9, 0)
    assert overlaps(_line_bounds(*miss), label)
    assert stroke_hits_box(*miss, label) is False
    assert stroke_collision("CR01 / top / 1 / index", miss, "HT02", label) is None
    struck = stroke_collision("CR01 / top / 1 / index", (0, 5, 10, 5, 0.4), "HT02", label)
    assert struck is not None
    assert "CR01" in struck.message and "HT02" in struck.message

    root = tree(tmp_path)
    save(root / "report-components" / "cards" / "columns.single.json", {
        "schema": "jarvisplot.component-format/draft-1",
        "type": "columns",
        "style": {"spans": [6]},
    })
    edit(root / "report-components" / "catalog.json", lambda data: data["cards"].__setitem__("columns.single", "cards/columns.single.json"))
    source = root / "report-components" / "report.json"

    def use_nested(data):
        data["blocks"] = [{
            "cid": "CL01",
            "type": "columns",
            "children": [
                {"blocks": [{"cid": "CL11", "type": "columns", "format": "columns.single", "children": [
                    {"blocks": [{"cid": "L01", "type": "label", "text": "NESTED"}]}
                ]}]},
                {"blocks": [{"cid": "P01", "type": "paragraph", "text": "The right column flows on its own."}]},
            ],
        }]

    edit(source, use_nested)
    nested = prepare(source, targets=("print",))
    from jarvisplot.report.manual import _extract

    plate = {"rows": [["CL11"]]}
    first, height = _extract(plate, nested.blocks, nested.frame.gutter)
    second = tuple(replace(item, y=item.y + height + nested.frame.gutter) for item in first)
    assert {item.cid for item in first} == {item.cid for item in second}
    assert first[0].y != second[0].y
    stacked = LayoutValidator().check_body(first + second, nested.fonts, nested.report_id)
    assert not any(item.code == "REPORT_PAGE_COLLISION" for item in stacked)


def test_a39_diagnostics_stay_ordered_and_export_keys_remain(plan, tmp_path):
    info = inspect_report(reference_report(), both=True)
    assert [item["cid"] for item in info["blocks"]][:4] == [block.cid for block in plan.blocks][:4]
    sample = info["blocks"][0]
    for key in ("cid", "type", "parent", "x", "y", "w", "content_h", "pad_bottom", "h", "space", "allocation", "content", "ink"):
        assert key in sample
    assert sample["space"] == "body"
    out = tmp_path / "export"
    build_report(reference_report(), out)
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert [item["cid"] for item in layout] == [block.cid for block in plan.blocks]
    assert "HD01" not in {item["cid"] for item in layout}
    assert next(item["format_id"] for item in layout if item["cid"] == "H101") == "heading_1"

    root = tree(tmp_path / "short")
    edit(root / "report-components" / "cards" / "figure.contour.json", lambda data: data["style"].__setitem__("cells_high", 12))
    failed = _fail(lambda: prepare(root / "report-components" / "report.json"))
    order = {block.cid: index for index, block in enumerate(plan.blocks)}
    keys = [(item.sheet or 0, order.get(item.cid or "", 10**6), item.role or "", item.code) for item in failed.diagnostics]
    assert keys == sorted(keys)
    overflow = next(item for item in failed.diagnostics if item.code == "REPORT_INK_OVERFLOW")
    assert overflow.scope == "body"
    assert overflow.source
    assert overflow.pointer
    assert "max_height_pt" in overflow.expected
    assert "min_height_pt" in overflow.actual

    invalid = tree(tmp_path / "invalid")
    edit(invalid / "report-components" / "cards" / "columns.json", lambda data: data["style"].__setitem__("spans", [6, 5]))
    style_failed = _fail(lambda: prepare(invalid / "report-components" / "report.json"))
    assert any(item.code == "REPORT_COLUMN_SPAN" and item.source for item in style_failed.diagnostics)


def test_a40_targets_agree_and_painting_reuses_frozen_operations(plan, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    validated = validate_report(reference_report())
    inspected = inspect_report(reference_report())
    assert validated["targets"] == ["print"]
    assert inspected["targets"] == ["print"]
    assert [item["cid"] for item in inspected["blocks"]] == [block.cid for block in plan.blocks]
    assert list(tmp_path.iterdir()) == []
    built = build_report(reference_report(), tmp_path / "out")
    exported = json.loads((tmp_path / "out" / "layout.json").read_text(encoding="utf-8"))
    assert [item["cid"] for item in exported] == [item["cid"] for item in inspected["blocks"]]
    assert "JarvisPLOT-Flow-Print.pdf" in built["outputs"]

    source = _quad(tmp_path / "quad")
    assert validate_report(source)["ok"] is True
    assert "REPORT_GUIDE_TRACK" in codes(_fail(lambda: validate_report(source, design=True)))
    edit(tree(tmp_path / "shared") / "report-components" / "report.json", lambda data: find(data, "P01").__setitem__("text", "W" * 80))
    shared = tmp_path / "shared" / "report" / "report-components" / "report.json"
    assert "REPORT_TEXT_OVERFLOW" in codes(_fail(lambda: validate_report(shared)))
    assert "REPORT_TEXT_OVERFLOW" in codes(_fail(lambda: validate_report(shared, design=True)))

    for block, frozen in zip(plan.blocks, plan.paint):
        if block.type != "figure":
            assert frozen is block
            continue
        assert isinstance(frozen.measured.operations[0], ClipOp)
        assert frozen.measured.operations[0].role == "protect"
        assert frozen.measured.operations[0].operations is block.measured.operations
    seen: list[int] = []
    import jarvisplot.report.render.pdf as pdf_module

    original = pdf_module.paint_operations

    def spy(canvas, fonts, operations, ox=0.0, oy=0.0):
        seen.append(id(operations))
        return original(canvas, fonts, operations, ox, oy)

    monkeypatch.setattr(pdf_module, "paint_operations", spy)
    render_pdf(plan, design=False, title="frozen")
    frozen_ids = {id(block.measured.operations) for block in plan.blocks if block.type == "figure"}
    assert frozen_ids <= set(seen)


HEADER = "Fit of \U0001D6FC and \U0001D6FD at 10\u207b\u00b3"
LONG_PLATE = "Heading and label typography in scientific reports"


def _walk(operations):
    for operation in operations:
        if isinstance(operation, ClipOp):
            yield from _walk(operation.operations)
        else:
            yield operation


def test_a41_short_scans_keep_a_positive_upward_viewport(plan, tmp_path):
    """Review 1. Eight cells must not invert Q. Twelve cells must not stack ticks."""
    figure = placed(plan, "FG01")
    viewport = next(region for region in figure.measured.regions if region.role == "viewport")
    content = next(region for region in figure.measured.regions if region.role == "content")
    assert viewport.h > 0 and viewport.w > 0
    assert viewport.h < content.h and viewport.w < content.w
    series = next(op for op in _walk(figure.measured.operations) if isinstance(op, PathOp) and op.role == "series")
    middle = series.points[len(series.points) // 2][1]
    assert series.points[0][1] < middle and series.points[-1][1] < middle

    short = tree(tmp_path / "eight")
    edit(short / "report-components" / "cards" / "figure.json", lambda data: data["style"].__setitem__("cells_high", 8))
    failed = _fail(lambda: prepare(short / "report-components" / "report.json"))
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_FIGURE_VIEWPORT")
    assert diagnostic.cid == "FG01"
    assert diagnostic.role == "viewport"
    assert diagnostic.pointer == "/style/cells_high"
    assert diagnostic.actual["plot_height_pt"] < 0
    assert diagnostic.target == "both"

    ticks = tree(tmp_path / "twelve")
    edit(ticks / "report-components" / "cards" / "figure.json", lambda data: data["style"].__setitem__("cells_high", 12))
    crowded = _fail(lambda: prepare(ticks / "report-components" / "report.json"))
    collision = next(item for item in crowded.diagnostics if item.code == "REPORT_PAGE_COLLISION" and item.role == "tick")
    assert collision.cid == "FG01"
    assert collision.card_pointer == "/style/cells_high"
    assert "Tick label" in collision.message
    assert collision.actual["plot_height_pt"] > 0


def test_a42_page_header_uses_the_body_glyph_service(plan, tmp_path):
    """Review 2. The header must reject the same missing scientific symbols as the body."""
    root = tree(tmp_path)
    edit(root / "page-components" / "header.json", lambda data: data["style"]["children"][1].__setitem__("text", HEADER))
    failed = _fail(lambda: prepare(root / "report-components" / "report.json"))
    diagnostic = next(item for item in failed.diagnostics if item.code == "REPORT_GLYPH_MISSING")
    assert diagnostic.cid == "HT01"
    assert MISSING <= set(diagnostic.expected)
    assert Path(plan.fonts.face("Title").path).name in diagnostic.message
    assert HEADER.split()[0] in diagnostic.message or "HT01" in diagnostic.message
    plain = tree(tmp_path / "plain")
    edit(plain / "page-components" / "header.json", lambda data: data["style"]["children"][1].__setitem__("text", "Fit of a and b"))
    assert placed(prepare(plain / "report-components" / "report.json"), "H101").y == placed(plan, "H101").y


def test_a43_table_rules_cannot_cross_cell_ink(plan, tmp_path):
    """Review 3. A rule inside its row can still strike the glyphs."""
    assert placed(plan, "TB01").h == 60
    root = tree(tmp_path)
    card = root / "report-components" / "cards" / "table.json"
    edit(card, lambda data: data["style"].__setitem__("rule_inset", 16))
    failed = _fail(lambda: prepare(root / "report-components" / "report.json"))
    hit = next(item for item in failed.diagnostics if item.code == "REPORT_PAGE_COLLISION" and item.role == "rule")
    assert hit.cid == "TB01"
    assert hit.pointer == "/style/rule_inset"
    assert hit.card_pointer == "/style/rule_inset"
    assert "field" in hit.message
    assert hit.expected["rule_inset"] == 16
    edit(card, lambda data: data["style"].__setitem__("rule_inset", 4))
    assert placed(prepare(root / "report-components" / "report.json"), "TB01").h == 60


def test_a44_marks_accents_and_sibling_ink(plan, tmp_path):
    """Review 4. Ordinary marks use all four sides. Optical text may overhang. Neighbors still collide."""
    caption = placed(plan, "CP01")
    for operation in (
        LineOp(-10, 4, 10, 4, "#132349", 0.4),
        LineOp(4, -10, 20, -10, "#132349", 0.4),
    ):
        marked = replace(caption, measured=replace(caption.measured, operations=caption.measured.operations + (operation,)))
        diagnostics = LayoutValidator().check_body(_swap(plan.blocks, "CP01", marked), plan.fonts, plan.report_id)
        assert any(item.code == "REPORT_INK_OVERFLOW" and item.cid == "CP01" for item in diagnostics)
    assert len(placed(plan, "P01").measured.lines) >= 2

    root = tree(tmp_path)
    report = root / "report-components" / "report.json"
    edit(report, lambda data: find(data, "H101").__setitem__("text", "Étude"))
    edit(report, lambda data: find(data, "CP01").__setitem__("text", "A"))
    accented = prepare(report)
    assert any("É" in op.text for op in _walk(placed(accented, "H101").measured.operations) if isinstance(op, TextOp))
    assert not LayoutValidator().check_body(accented.blocks, accented.fonts, accented.report_id)

    stacked = tree(tmp_path / "stacked")
    edit(stacked / "report-components" / "cards" / "heading_1.json", lambda data: data["style"].update(size=40, line_height=30, offset=[0, 0]))

    def use_stack(data):
        find(data, "H101")["text"] = "H" * 12
        data["blocks"].insert(2, {"cid": "H102", "type": "heading_1", "text": "É" * 12})

    edit(stacked / "report-components" / "report.json", use_stack)
    failed = _fail(lambda: prepare(stacked / "report-components" / "report.json", targets=("print",)))
    collision = next(item for item in failed.diagnostics if item.code == "REPORT_PAGE_COLLISION" and item.role == "ink")
    assert {collision.cid, collision.peer} == {"H101", "H102"}
    assert "ink overlaps" in collision.message


def test_a45_cleanup_failure_keeps_the_committed_generation(tmp_path, monkeypatch):
    """Review 5. Deleting a backup after replacement must not restore an older file."""
    from jarvisplot.report.export import publish_bytes

    out = tmp_path / "out"
    out.mkdir()
    first = out / "one.bin"
    second = out / "two.bin"
    extra = out / "figures" / "three.bin"
    unrelated = out / "unrelated.txt"
    first.write_bytes(b"old-one")
    second.write_bytes(b"old-two")
    unrelated.write_bytes(b"leave-me")
    payloads = {first: b"new-one", second: b"new-two", extra: b"new-three"}
    real_unlink = Path.unlink
    for position in (1, 2):
        first.write_bytes(b"old-one")
        second.write_bytes(b"old-two")
        if extra.exists():
            extra.unlink()
        seen = {"n": 0}

        def boom(self, missing_ok=False, position=position, seen=seen):
            if self.name.endswith(".bak"):
                seen["n"] += 1
                if seen["n"] == position:
                    raise OSError("injected cleanup")
            return real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", boom)
        with pytest.raises(OSError, match="committed"):
            publish_bytes(dict(payloads))
        monkeypatch.setattr(Path, "unlink", real_unlink)
        assert first.read_bytes() == b"new-one"
        assert second.read_bytes() == b"new-two"
        assert extra.read_bytes() == b"new-three"
        assert unrelated.read_bytes() == b"leave-me"


def test_a46_frozen_sheets_expose_boxes_and_reject_guide_collisions(plan, tmp_path, monkeypatch):
    """Review 6. Paint the composed sheet. Collide guide labels. Skip the unpainted row ruler."""
    info = inspect_report(reference_report(), both=True)
    visible = [item for item in info["occurrences"] if item["visible"]]
    assert visible
    assert all(item["allocation"] and item["content"] and item["ink"] for item in visible)
    hidden = [item for item in info["occurrences"] if not item["visible"]]
    assert [item["cid"] for item in hidden] == ["RR01"]
    column = next(item for item in info["occurrences"] if item["address"] == "sheet 1 / CR01")
    assert column["ink"]["y"] < plan.frame.margin_y
    assert column["allocation"]["y"] == 0
    for item in visible:
        assert item["space"] == "sheet"
        for a, b in (("allocation", "content"), ("content", "ink")):
            for pos, length in (("x", "w"), ("y", "h")):
                assert item[a][pos] <= item[b][pos] + 1e-6
                assert item[b][pos] + item[b][length] <= item[a][pos] + item[a][length] + 1e-6
    assert any(item["cid"] == "HR01" and "/ cid" in item["address"] for item in info["occurrences"])
    assert any(item["cid"] == "HR01" and item["address"].endswith("/ height") for item in info["occurrences"])
    assert len(info["repeated_sheet"]) == len(info["occurrences"])
    body = info["blocks"]
    assert all(item["allocation"] and item["content"] and item["ink"] for item in body)

    calls: list[str] = []
    import jarvisplot.report.components.base as base
    import jarvisplot.report.components.page as page_components
    import jarvisplot.report.components.rulers as rulers

    def watch(label, original):
        def wrapped(self, *args, **kwargs):
            calls.append(label)
            return original(self, *args, **kwargs)
        return wrapped

    monkeypatch.setattr(base.AbstractComponent, "measure", watch("measure", base.AbstractComponent.measure))
    monkeypatch.setattr(page_components.HeaderComponent, "compose", watch("header", page_components.HeaderComponent.compose))
    monkeypatch.setattr(rulers.ColumnRulerComponent, "compose", watch("column", rulers.ColumnRulerComponent.compose))
    monkeypatch.setattr(rulers.HeightRulerComponent, "compose", watch("height", rulers.HeightRulerComponent.compose))
    render_pdf(plan, design=True, title="frozen design")
    render_pdf(plan, design=False, title="frozen print")
    assert calls == []

    from reportlab.pdfgen.canvas import Canvas

    from jarvisplot.report.render.pdf import paint_sample, sample_layers

    layers = sample_layers(plan, plan.blocks, plan.frame.content_h, True)
    calls.clear()
    paint_sample(Canvas(BytesIO(), pagesize=(40, 40)), plan, plan.blocks, 0, plan.frame.content_h, True, layers)
    assert calls == []

    reading = tree(tmp_path / "reading")
    edit(reading / "page-components" / "column.json", lambda data: data["style"]["reading"]["offset"].__setitem__(0, 0))
    edit(reading / "page-components" / "column.json", lambda data: data["style"]["reading"]["offset"].__setitem__(1, 0))
    collided = _fail(lambda: prepare(reading / "report-components" / "report.json"))
    assert any(item.code == "REPORT_PAGE_COLLISION" and "index" in item.message and "reading" in item.message for item in collided.diagnostics)

    heights = tree(tmp_path / "height")
    edit(heights / "page-components" / "height.json", lambda data: data["style"]["height_offset"].__setitem__(0, 0))
    edit(heights / "page-components" / "height.json", lambda data: data["style"]["height_offset"].__setitem__(1, 0))
    overprint = _fail(lambda: prepare(heights / "report-components" / "report.json"))
    assert any(item.code == "REPORT_PAGE_COLLISION" and "/ cid" in item.message and "/ height" in item.message for item in overprint.diagnostics)

    flow = tree(tmp_path / "flow-row")
    edit(flow / "page-components" / "row.json", lambda data: data["style"]["side_offsets"].__setitem__("left", -100))
    assert prepare(flow / "report-components" / "report.json").blocks
    frame = _fail(lambda: build_frame(flow / "frame-only.json", tmp_path / "frame-out"))
    assert "REPORT_PAGE_BOUNDS" in codes(frame)


def test_a47_manual_titles_use_the_sheet_contract(tmp_path):
    """Review 7. A long plate title must fail before the manual is published."""
    valid = build_manual(reference_manual(), tmp_path / "valid")
    assert valid["pages"] == 17
    root = tree(tmp_path / "long")
    spec = root / "component.manual.flow3.json"
    edit(spec, lambda data: data["plates"][1].__setitem__("name", LONG_PLATE))
    out = tmp_path / "rejected"
    failed = _fail(lambda: build_manual(spec, out))
    assert any(item.code in {"REPORT_MANUAL", "REPORT_PAGE_COLLISION"} and LONG_PLATE in item.message for item in failed.diagnostics)
    assert not (out / "JarvisPLOT-Component-Manual.pdf").exists()


def test_a48_empty_clips_and_aggregated_figure_extents(plan, tmp_path):
    """Review 8. An empty clip is not an open clip. Figure diagnostics name the real extent."""
    fonts = plan.fonts
    nested = ClipOp(0, 0, 10, 10, (
        ClipOp(20, 20, 10, 10, (RectOp(21, 21, 2, 2, fill="#000000"),), role="viewport"),
    ), role="viewport")
    primitives, visible, error = measure_ink((nested,), fonts)
    assert error is None and visible is None
    assert primitives[0].raw is not None and primitives[0].visible is None
    open_clip = measure_ink((RectOp(21, 21, 2, 2, fill="#000000"),), fonts)
    assert open_clip[1] is not None and open_clip[1].w == 2
    contained = ClipOp(0, 0, 30, 30, (
        ClipOp(20, 20, 10, 10, (RectOp(21, 21, 2, 2, fill="#000000"),), role="viewport"),
    ), role="viewport")
    fitted, seen, _err = measure_ink((contained,), fonts)
    assert seen is not None and fitted[0].visible is not None and fitted[0].visible.w > 0

    root = tree(tmp_path)
    edit(root / "report-components" / "cards" / "figure.contour.json", lambda data: data["style"].__setitem__("cells_high", 12))
    source = root / "report-components" / "report.json"
    failed = _fail(lambda: validate_report(source, design=True))
    assert all(item.target == "design" for item in failed.diagnostics)
    overflows = [item for item in failed.diagnostics if item.code == "REPORT_INK_OVERFLOW" and item.cid == "FG02"]
    assert overflows
    assert overflows[0].role == "axis"
    required = [item.actual["min_height_pt"] for item in overflows]
    assert overflows[0].actual["min_height_pt"] == max(required)
    assert overflows[0].actual["min_height_pt"] > overflows[0].expected["max_height_pt"]


def test_a49_fira_configuration_renders_and_can_overflow(tmp_path):
    """Review 9. The alternate font card is a real render path. It does not replace the reference faces."""
    root = tree(tmp_path)
    report = root / "report-components" / "report.json"

    def use_fira(data):
        data["fonts"] = "../fonts-fira.json"
        data["title"] = "Fira"
        data["blocks"] = [{"cid": "L01", "type": "label", "text": "Fira"}]

    edit(report, use_fira)
    out = tmp_path / "fira"
    built = build_report(report, out)
    assert "JarvisPLOT-Flow-Print.pdf" in built["outputs"]
    from pypdf import PdfReader

    resources = PdfReader(out / "JarvisPLOT-Flow-Print.pdf").pages[0]["/Resources"]["/Font"]
    embedded = " ".join(str(item.get("/BaseFont", "")) for item in resources.values())
    assert "Fira" in embedded
    reference = prepare(reference_report())
    assert Path(reference.fonts.face("Body").path).name in {"Arial.ttf", "LiberationSans-Regular.ttf"}

    full = tree(tmp_path / "full")
    # Pin the wrapping metrics for this specific page-overflow boundary.
    edit(full / "report-components/cards/heading_1.json",
         lambda data: data["style"].update(size=29, offset=[0, 0]))
    edit(full / "report-components" / "report.json", lambda data: data.__setitem__("fonts", "../fonts-fira.json"))
    overflow = _fail(lambda: prepare(full / "report-components" / "report.json"))
    assert any(item.code == "REPORT_PAGE_OVERFLOW" and item.cid == "D02" for item in overflow.diagnostics)


def test_a50_header_uses_real_ink_and_sheet_bounds(tmp_path):
    root = tree(tmp_path)
    report = root / "report-components/report.json"
    header = root / "page-components/header.json"
    edit(header, lambda d: d["style"]["children"][1].update(text="Énergie / Étude"))
    plan = prepare(report)
    items = {i.cid: i for i in plan.sheet.occurrences}
    title = items["HT01"]
    assert title.parent_id == items["HD01"].address
    assert title.ink[1] < title.y
    assert title.space == "sheet"
    assert title.y == pytest.approx(10)
    edit(header, lambda d: d["style"].update(offset=0))
    with pytest.raises(ReportFailure) as exc:
        build_report(report, tmp_path / "out")
    assert any(d.cid == "HT01" and d.code == "REPORT_PAGE_BOUNDS" for d in exc.value.diagnostics)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("nested", [False, True])
def test_a51_overhang_across_regions(tmp_path, nested):
    root = tree(tmp_path)
    report = root / "report-components/report.json"
    card = root / "report-components/cards/heading_1.json"
    edit(card, lambda d: d["style"].update(size=40, line_height=30, offset=[0, 0]))
    first = dict(cid="H101", type="heading_1", text="H" * 12)
    if nested:
        left = dict(cid="H102", type="heading_1", text="É" * 9)
        right = dict(cid="H103", type="heading_1", text="TEST")
        blocks = [first, dict(cid="CL01", type="columns", children=[dict(blocks=[left]), dict(blocks=[right])])]
    else:
        first["text"] += " " + "É" * 12
        blocks = [first]
    edit(report, lambda d: d.update(blocks=blocks))
    assert "REPORT_PAGE_COLLISION" in codes(_fail(lambda: validate_report(report)))
    edit(card, lambda d: d["style"].update(line_height=45))
    assert validate_report(report)["ok"]


@pytest.mark.parametrize("item", [1, 3])
def test_a52_fixed_glyphs(tmp_path, item):
    root = tree(tmp_path)
    source = root / "report.example.json"
    data = load(source)
    node = data["pages"][0]["items"][item]
    if item == 1:
        node["text"] = "Fit of 𝛼 and 𝛽 at 10⁻³"
    else:
        node["rows"][1][0] = "𝛼"
    save(source, data)
    failure = _fail(lambda: build_frame(source, tmp_path / "out"))
    assert any(d.cid == node["id"] and d.code == "REPORT_GLYPH_MISSING" for d in failure.diagnostics)


def test_a53_viewport_is_the_actual_data_clip(plan):
    for block in plan.blocks:
        if block.type != "figure":
            continue
        viewport = next(r for r in block.measured.regions if r.role == "viewport")
        clips = [o for o in block.measured.operations if isinstance(o, ClipOp) and o.role == "viewport"]
        assert clips
        for op in clips:
            assert (op.x, op.y, op.w, op.h) == (viewport.x, viewport.y, viewport.w, viewport.h)


@pytest.mark.parametrize("file,path,value", [
    ("column", "dimension.offset", 4),
    ("column", "dimension.offset", 100),
    ("height", "lanes.first.label", 2),
    ("height", "lanes.first.tick", 10),
    ("height", "legend.top", -64),
])
def test_a54_dimensions_and_body_are_protected(tmp_path, file, path, value):
    root = tree(tmp_path)
    report = root / "report-components/report.json"
    card = root / f"page-components/{file}.json"
    data = load(card)
    record = data["style"]
    *parents, key = path.split(".")
    for name in parents:
        record = record[name]
    record[key] = value
    save(card, data)
    assert validate_report(report)["ok"]
    failure = _fail(lambda: validate_report(report, design=True))
    assert codes(failure) & {"REPORT_PAGE_COLLISION", "REPORT_PAGE_BOUNDS"}
    assert all(d.target == "design" for d in failure.diagnostics)
    assert any(d.card_pointer == "/style/" + path.replace(".", "/")
               and d.pointer and Path(d.source).name == card.name for d in failure.diagnostics)


def test_a55_measure_once(plan, monkeypatch):
    import jarvisplot.report.validate as validator
    original = validator.measure_ink
    seen = []
    def spy(operations, fonts):
        if operations:
            seen.append(id(operations))
        return original(operations, fonts)
    monkeypatch.setattr(validator, "measure_ink", spy)
    assert not LayoutValidator().check_body(plan.blocks, plan.fonts, plan.report_id)
    assert len(seen) <= len(plan.blocks)


def test_a56_proofs_complete_layout_before_paint(tmp_path, monkeypatch):
    from reportlab.pdfgen.canvas import Canvas
    from jarvisplot.report.api import build_proof
    from jarvisplot.report.components.rulers import ColumnRulerComponent
    from jarvisplot.report.components.page import HeaderComponent
    active = False
    init = Canvas.__init__
    def start(self, *args, **kwargs):
        nonlocal active
        active = True
        init(self, *args, **kwargs)
    monkeypatch.setattr(Canvas, "__init__", start)
    def guard(original):
        def compose(*args, **kwargs):
            assert not active, "Found composition after PDF rendering began"
            return original(*args, **kwargs)
        return compose
    for cls in (HeaderComponent, ColumnRulerComponent):
        monkeypatch.setattr(cls, "compose", guard(cls.compose))
    build_manual(reference_manual(), tmp_path)
    active = False
    build_proof(tmp_path)
    sheets = load(tmp_path / "manual.layout.json")["sheets"]
    assert len(sheets) == 17
    for sheet in sheets:
        records = sheet["occurrences"]
        ids = {item["occurrence_id"] for item in records}
        assert len(ids) == len(records)
        assert all(row.get("parent_id") in ids | {None, sheet["id"]} for row in records)


def test_a57_published_boxes_match_inspection(tmp_path):
    from jarvisplot.report.boxes import contains

    build_report(reference_report(), tmp_path, both=True)
    info = inspect_report(reference_report(), both=True)
    page = load(tmp_path / "page.layout.json")
    assert page == info["occurrences"]
    for record in page + load(tmp_path / "layout.json"):
        if record.get("visible", True):
            assert contains(Box(**record["allocation"]), Box(**record["content"]))
            assert contains(Box(**record["content"]), Box(**record["ink"]))


def test_a58_card_offset_is_literal(tmp_path):
    root = tree(tmp_path)
    source = root / "report-components/report.json"
    card = root / "report-components/cards/paragraph.json"
    edit(card, lambda d: d["style"].update(offset=[2, 1]))
    edit(source, lambda d: d.update(blocks=[dict(cid="P01", type="paragraph", text="Text")]))
    op = prepare(source).blocks[0].measured.operations[0]
    assert (op.x, op.y) == (2, 1)
    edit(card, lambda d: d["style"].update(offset=[2, 99]))
    before = card.read_bytes()
    problem = _fail(lambda: build_report(source, tmp_path / "out")).diagnostics[0]
    assert problem.cid == "P01" and problem.card_pointer == "/style/offset" and problem.actual == 99
    assert not (tmp_path / "out").exists()
    assert card.read_bytes() == before


def test_a59_series_pixels_are_clipped_in_both_backends(tmp_path, monkeypatch, plan):
    import fitz
    from PIL import Image
    from jarvisplot.report.figures import AnalyticalFigures

    original = AnalyticalFigures.operations

    def operations(self, content, width, height, fonts):
        items = original(self, content, width, height, fonts)
        if content.kind == "scan":
            items += (RectOp(5, 5, 12, 12, fill="#FF0000", role="series"),
                      RectOp(25, 35, 10, 10, fill="#FF0000", role="series"))
        return items

    monkeypatch.setattr(AnalyticalFigures, "operations", operations)
    build_report(reference_report(), tmp_path)
    fg = placed(plan, "FG01")
    with fitz.open(tmp_path / "JarvisPLOT-Flow-Print.pdf") as pdf:
        pixels = pdf[0].get_pixmap(matrix=fitz.Matrix(4, 4))
    with Image.open(tmp_path / "figures/FG01.png") as img:
        for x, y, visible in [(10, 10, False), (27, 40, False), (32, 40, True)]:
            png = img.getpixel((4*x, 4*y))[:3]
            rgb = pixels.pixel(round(4*(plan.frame.margin_x + fg.x + x)),
                               round(4*(plan.frame.margin_y + fg.y + y)))
            assert (png == (255, 0, 0)) == visible
            assert (rgb == (255, 0, 0)) == visible


def test_a60_header_accents_cannot_touch_adjacent_fields(tmp_path):
    root = tree(tmp_path)
    source = root / "report-components/report.json"
    header = root / "page-components/header.json"
    subtitle = root / "page-components/subtitle.json"
    edit(subtitle, lambda d: d["style"].update(font="Title", size=15))
    edit(header, lambda d: d["style"]["children"][1].update(text="gggggg"))
    edit(header, lambda d: d["style"]["children"][2].update(text="ÉÉÉÉ", dy=15))
    failure = _fail(lambda: validate_report(source))
    assert any(d.role == "band" and {d.cid, d.peer} == {"HT01", "HT02"}
               for d in failure.diagnostics)
    edit(header, lambda d: d["style"]["children"][2].update(dy=20))
    assert validate_report(source)["ok"]


def test_design_component_boxes_follow_exported_geometry(plan, tmp_path):
    """The design layer must trace actual body and page boxes in body coordinates."""
    from jarvisplot.report.export import layout_records

    records = layout_records(plan.blocks, plan.fonts)
    for key in ("allocation", "content", "ink"):
        rectangles = [
            (op.x, op.y, op.w, op.h) for op in plan.sheet.annotations
            if isinstance(op, RectOp) and op.role == f"box.{key}"
        ]
        expected = [tuple(item[key][k] for k in ("x", "y", "w", "h")) for item in records if item[key]]
        for item in plan.sheet.occurrences:
            if item.visible and item.scope == "page" and getattr(item, key):
                x, y, w, h = getattr(item, key)
                expected.append((x - plan.frame.margin_x, y - plan.frame.margin_y, w, h))
        assert rectangles == expected
    root = tree(tmp_path)
    card = root / "page-components/height.json"
    edit(card, lambda d: d["style"]["boxes"]["ink"].update(visible=False))
    edited = prepare(root / "report-components/report.json")
    assert geometry(edited) == geometry(plan)
    assert not any(op.role == "box.ink" for op in edited.sheet.annotations)
    assert any(op.role == "box.content" for op in edited.sheet.annotations)
    assert any(op.role == "box.allocation" for op in edited.sheet.annotations)
