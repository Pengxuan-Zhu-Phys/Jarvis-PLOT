"""Integration tests for the shared font library using synthetic font fixtures."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading

import pytest

from jarvisplot.client import main
from jarvisplot.fonts import check_fonts, reset_font_card, resolve_font, update_font_card
from jarvisplot.fontsys.adapters import register_adapter, renderer_compatibility, report_embedding
from jarvisplot.fontsys.adapters import FontAdapter, clear_compatibility_cache, _ADAPTERS
from jarvisplot.fontsys.installer import InstallError, _fetch, install_file, install_standard, remove_face
from jarvisplot.fontsys.registry import files_root, read_registry
from jarvisplot.verbs.fonts import _render_human

ROOT = Path(__file__).resolve().parents[1]
REPO_EXAMPLE = ROOT / "Example" / "publication"


def _names(family: str, style: str, ps_name: str) -> dict:
    label = f"{family} {style}"
    return {
        "familyName": family,
        "styleName": style,
        "typographicFamily": family,
        "typographicSubfamily": style,
        "uniqueFontIdentifier": ps_name,
        "fullName": label,
        "psName": ps_name,
        "version": "Version 1.000",
    }


_ASCII = "".join(chr(code) for code in range(32, 127))


def _write_face(path: Path, *, family: str, weight: int, style: str, ps_name: str,
                advance: int, glyphs: str | None = None, variable: bool = False, cff: bool = False) -> Path:
    """Write one standalone face. The default cmap covers printable ASCII."""
    if glyphs is None:
        glyphs = _ASCII
    glyphs = "".join(dict.fromkeys(char for char in glyphs if char not in " "))
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.pens.t2CharStringPen import T2CharStringPen

    path.parent.mkdir(parents=True, exist_ok=True)
    order = [".notdef", "space", *glyphs]
    cmap = {32: "space"}
    for index, char in enumerate(glyphs):
        cmap[ord(char)] = char

    def outline(pen, width):
        pen.moveTo((40, 0))
        pen.lineTo((width - 40, 0))
        pen.lineTo((width - 40, 680))
        pen.lineTo((40, 680))
        pen.closePath()

    if cff:
        builder = FontBuilder(1000, isTTF=False)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(cmap)
        strings = {}
        for name in order:
            pen = T2CharStringPen(advance if name not in {".notdef", "space"} else 300, None)
            if name not in {".notdef", "space"}:
                outline(pen, advance)
            strings[name] = pen.getCharString()
        builder.setupCFF(ps_name, {"FullName": f"{family} {style}"}, strings, {})
        builder.setupHorizontalMetrics({
            name: (advance if name not in {".notdef", "space"} else 300, 0) for name in order
        })
    else:
        builder = FontBuilder(1000, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(cmap)
        glyf = {}
        metrics = {}
        for name in order:
            pen = TTGlyphPen(None)
            width = 300 if name in {".notdef", "space"} else advance
            if name not in {".notdef", "space"}:
                outline(pen, width)
            glyf[name] = pen.glyph()
            metrics[name] = (width, 0)
        builder.setupGlyf(glyf)
        builder.setupHorizontalMetrics(metrics)
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    if style == "italic":
        selection = 1
    elif style == "oblique":
        selection = 512
    elif weight >= 700:
        selection = 32
    else:
        selection = 64
    builder.setupNameTable(_names(family, style.title() if style != "normal" else "Regular", ps_name))
    builder.setupOS2(
        sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200,
        usWeightClass=weight, fsSelection=selection, sCapHeight=700, sxHeight=500, achVendID="JPLT",
    )
    builder.setupPost()
    if "head" not in builder.font:
        builder.setupHead()
    mac_style = 0
    if style == "italic":
        mac_style |= 2
    if weight >= 700:
        mac_style |= 1
    builder.font["head"].macStyle = mac_style
    if variable and not cff:
        builder.setupFvar([("wght", 200, weight, 900, "Weight")], [{
            "location": {"wght": weight},
            "stylename": "Regular",
            "postscriptfontname": ps_name,
        }])
    builder.save(path)
    return path


def _write_ttc(path: Path, faces: list[Path]) -> Path:
    from fontTools.ttLib import TTCollection, TTFont

    collection = TTCollection()
    collection.fonts = [TTFont(str(face)) for face in faces]
    path.parent.mkdir(parents=True, exist_ok=True)
    collection.save(str(path))
    return path


def _catalog(tmp_path: Path, archive_id: str, member: Path, family: str, weight: int) -> Path:
    import hashlib
    import zipfile

    blob = member.read_bytes()
    archive = tmp_path / f"{archive_id}.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(member.name, blob)
    license_path = tmp_path / f"{archive_id}-LICENSE"
    license_path.write_text("This font is licensed under the SIL Open Font License, Version 1.1.\n", encoding="utf-8")
    catalog = tmp_path / f"{archive_id}-catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "name": archive_id,
        "archives": [{
            "id": archive_id,
            "version": "1.0.0",
            "url": archive.as_uri(),
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "format": "zip",
            "license": "OFL-1.1",
            "license_url": license_path.as_uri(),
            "license_sha256": hashlib.sha256(license_path.read_bytes()).hexdigest(),
            "files": [{
                "member": member.name,
                "filename": member.name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "family": family,
                "weight": weight,
                "style": "normal",
            }],
        }],
    }), encoding="utf-8")
    return catalog


def _fonts_json(*arguments):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(["fonts", *arguments, "--json"])
    text = stdout.getvalue()
    payload = json.loads(text) if text.strip() else {}
    return code, payload, stderr.getvalue()


def _report_json(*arguments):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(["report", *arguments, "--json"])
    text = stdout.getvalue()
    return code, json.loads(text) if text.strip() else {}, stderr.getvalue()


def _binding_card(family: str, *, fallbacks: dict | None = None, weight="regular") -> dict:
    card = {
        "schema": "jarvisplot.report-fonts/2",
        "bindings": {
            alias: {"family": family, "weight": weight, "style": "normal"}
            for alias in ("Title", "Body", "Semi", "Reg")
        },
    }
    if fallbacks:
        card["fallbacks"] = fallbacks
    return card


def _report(folder: Path, *, fonts: str | None, blocks: list, sources: dict | None = None,
            formats: str = "@report/report-components/catalog.json") -> Path:
    document = {
        "schema": "jarvisplot.report/flow-draft-3",
        "report_id": "font-probe",
        "title": "Font probe",
        "frame": "@report/a4-reference-frame.json",
        "formats": formats,
        "ruler": {"step": 5, "major": 25, "minor_length": 1.55, "major_length": 3.6},
        "sources": sources or {},
        "pages": [{"title": "One", "blocks": blocks}],
    }
    if fonts is not None:
        document["fonts"] = fonts
    path = folder / "report.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _locations(payload: dict) -> list[str]:
    found = []
    for row in payload.get("results") or payload.get("data", {}).get("results") or []:
        for use in row.get("uses") or []:
            if use.get("location"):
                found.append(use["location"])
    return found


# strict weight and status


def test_exact_weight_has_no_numeric_tolerance(tmp_path):
    family = "Jarvis Exact Weight"
    regular = _write_face(tmp_path / "regular.ttf", family=family, weight=400, style="normal",
                          ps_name="JarvisExact-Regular", advance=600)
    semi = _write_face(tmp_path / "semi.ttf", family=family, weight=600, style="normal",
                       ps_name="JarvisExact-Semi", advance=640)
    bold = _write_face(tmp_path / "bold.ttf", family=family, weight=700, style="normal",
                       ps_name="JarvisExact-Bold", advance=700)
    install_file(regular)
    install_file(semi)
    install_file(bold)
    for weight, actual in (("normal", 400), (600, 600), ("bold", 700)):
        found = resolve_font(family, weight=weight, strict=True)
        assert found["status"] == "EXACT", found
        assert found["ok"] is True
        assert found["actual_weight"] == actual
        assert found["weight_ok"] is True
    near = resolve_font(family, weight=449, strict=True)
    farther = resolve_font(family, weight=450, strict=True)
    for row in (near, farther):
        assert row["actual_weight"] == 400
        assert row["status"] != "EXACT"
        assert row["ok"] is False
        assert row["weight_ok"] is False


def test_missing_semibold_is_not_silently_replaced_by_bold(tmp_path):
    family = "Jarvis Mono Gap"
    regular = _write_face(tmp_path / "reg.ttf", family=family, weight=400, style="normal",
                          ps_name="JarvisGap-Regular", advance=600)
    bold = _write_face(tmp_path / "bold.ttf", family=family, weight=700, style="normal",
                       ps_name="JarvisGap-Bold", advance=720)
    install_file(regular)
    install_file(bold)
    update_font_card("mono", family)
    try:
        regular_face = resolve_font("@mono")
        bold_face = resolve_font("@mono", weight="bold")
        semi = resolve_font("@mono", weight=600)
        assert regular_face["status"] == "EXACT" and regular_face["actual_weight"] == 400
        assert bold_face["status"] == "EXACT" and bold_face["actual_weight"] == 700
        assert semi["status"] == "MISSING" and semi["ok"] is False
        assert semi["actual_weight"] != 600
        from jarvisplot.fontsys.inventory import font_inventory
        overview = next(row for row in font_inventory()["aliases"] if row["alias"] == "mono")
        assert overview["status"] == "MISSING"
        assert overview["ok"] is False
        assert any(item["weight"] == 600 and item["status"] == "MISSING" for item in overview["requirements"])
        checked = check_fonts()
        assert checked["ok"] is False
        from jarvisplot.report.diagnostics import ReportFailure
        from jarvisplot.report.fonts import load_font_book
        with pytest.raises(ReportFailure) as caught:
            load_font_book()
        assert any(item.code == "REPORT_FONT_MISSING" for item in caught.value.diagnostics)
        from jarvisplot.flowchart import _shared_font
        with pytest.raises(ValueError):
            _shared_font("@mono", 600, 8)
        branded = _shared_font("@mono", "normal", 8)
        assert Path(branded.get_file()).resolve() == Path(regular_face["file"]).resolve()
    finally:
        reset_font_card("mono")


def test_italic_and_oblique_stay_distinct_and_substitution_is_declared(tmp_path, monkeypatch):
    family = "Jarvis Style Split"
    regular = _write_face(tmp_path / "reg.ttf", family=family, weight=400, style="normal",
                          ps_name="JarvisStyle-Regular", advance=500)
    italic = _write_face(tmp_path / "italic.ttf", family=family, weight=400, style="italic",
                         ps_name="JarvisStyle-Italic", advance=520)
    oblique = _write_face(tmp_path / "oblique.ttf", family=family, weight=400, style="oblique",
                          ps_name="JarvisStyle-Oblique", advance=540)
    install_file(regular)
    install_file(italic)
    install_file(oblique)
    assert resolve_font(family, style="italic")["actual_style"] == "italic"
    assert resolve_font(family, style="oblique")["actual_style"] == "oblique"
    assert Path(resolve_font(family, style="italic")["file"]) != Path(resolve_font(family, style="oblique")["file"])
    only = "Jarvis Upright Only"
    install_file(_write_face(tmp_path / "upright.ttf", family=only, weight=400, style="normal",
                             ps_name="JarvisUpright-Regular", advance=500))
    missing_italic = resolve_font(only, style="italic", strict=True)
    assert missing_italic["status"] == "MISSING" and missing_italic["style_ok"] is False
    near = resolve_font(only, weight=449)
    assert near["status"] == "MISSING"
    monkeypatch.setattr(
        "jarvisplot.fontsys.resolver.substitution",
        lambda: {"nearest_weight": True, "declared_family_chain": True},
    )
    substituted = resolve_font(only, weight=450)
    assert substituted["status"] == "SUBSTITUTED"
    assert substituted["actual_weight"] == 400
    assert substituted["ok"] is True
    strict = resolve_font(only, weight=450, strict=True)
    assert strict["status"] == "SUBSTITUTED" and strict["ok"] is False


def test_variable_font_is_exact_only_at_its_default_instance(tmp_path):
    family = "Jarvis Variable Probe"
    path = _write_face(tmp_path / "variable.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisVariable-Regular", advance=610, variable=True)
    install_file(path)
    default = resolve_font(family, weight=400)
    assert default["status"] == "EXACT" and default["ok"] is True
    shifted = resolve_font(family, weight=700)
    assert shifted["status"] != "EXACT"
    assert shifted["ok"] is False
    assert "variable" in (shifted.get("reason") or "")


# PDF embedding


def test_report_embedding_accepts_truetype_and_rejects_cff(tmp_path):
    from reportlab.pdfbase import pdfmetrics

    family = "Jarvis Embed"
    ttf = _write_face(tmp_path / "ok.ttf", family=family, weight=400, style="normal",
                      ps_name="JarvisEmbed-Regular", advance=600)
    cff = _write_face(tmp_path / "cff.otf", family="Jarvis CFF", weight=400, style="normal",
                      ps_name="JarvisCFF-Regular", advance=600, cff=True)
    corrupt = tmp_path / "corrupt.otf"
    corrupt.write_bytes(b"not a font")
    before = set(pdfmetrics.getRegisteredFontNames())
    good = report_embedding(ttf)
    bad = report_embedding(cff)
    broken = report_embedding(corrupt)
    assert set(pdfmetrics.getRegisteredFontNames()) == before
    assert good["compatible"] is True
    assert bad["compatible"] is False
    assert "postscript" in bad["reason"].casefold() or "embed" in bad["reason"].casefold()
    assert broken["compatible"] is False
    install_file(ttf)
    install_file(cff)
    update_font_card("body", "Jarvis CFF")
    try:
        figure = check_fonts(used_by="figure")
        assert all(row.get("alias") != "body" for row in figure["results"])
        body = next(row for row in check_fonts()["results"] if row.get("alias") == "body" and row.get("weight") in {"normal", "regular", 400})
        assert body["renderers"]["figure"]["compatible"] is True
        assert body["renderers"]["report"]["compatible"] is False
        assert check_fonts()["ok"] is False
        assert figure["ok"] is True
    finally:
        reset_font_card("body")


def test_preflight_then_pdf_embedding_uses_the_same_file(tmp_path):
    from reportlab.pdfgen import canvas

    family = "Jarvis PDF Body"
    face = _write_face(tmp_path / "body.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisPDFBody-Regular", advance=640, glyphs="AB")
    install_file(face)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card(family)), encoding="utf-8")
    from jarvisplot.report.fonts import load_font_book

    checked = resolve_font(family, text="AB")
    assert checked["ok"] is True and checked["renderers"]["report"]["compatible"] is True
    book = load_font_book(card=card)
    assert Path(book.face("Body").path).resolve() == Path(checked["file"]).resolve()
    pdf = tmp_path / "embedded.pdf"
    drawing = canvas.Canvas(str(pdf))
    drawing.setFont(book.face("Body").registered, 12)
    drawing.drawString(72, 72, "AB")
    drawing.save()
    payload = pdf.read_bytes()
    assert b"JarvisPDFBody-Regular" in payload or b"JarvisPDFBody" in payload
    assert pdf.stat().st_size > 400


def test_missing_glyph_metrics_fail_the_report_adapter(tmp_path, monkeypatch):
    family = "Jarvis Metrics"
    face = _write_face(tmp_path / "metrics.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisMetrics-Regular", advance=600)
    real = report_embedding.__wrapped__ if hasattr(report_embedding, "__wrapped__") else None

    class _Empty:
        face = type("Face", (), {"charWidths": None, "ascent": None, "descent": None})()

    monkeypatch.setattr("reportlab.pdfbase.ttfonts.TTFont", lambda *args, **kwargs: _Empty())
    status = report_embedding(face)
    assert status["compatible"] is False
    assert "metric" in status["reason"].casefold()
    del real


# TTC identity


def test_explicit_ttc_is_not_replaced_by_another_installed_family(tmp_path):
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    from jarvisplot.forest_text import font_path, text_metrics_mm

    family = "Jarvis Collision"
    standalone = _write_face(tmp_path / "standalone.ttf", family=family, weight=400, style="normal",
                             ps_name="JarvisCollision-System", advance=400)
    regular = _write_face(tmp_path / "col-regular.ttf", family=family, weight=400, style="normal",
                          ps_name="JarvisCollision-Regular", advance=800)
    bold = _write_face(tmp_path / "col-bold.ttf", family=family, weight=700, style="normal",
                       ps_name="JarvisCollision-Bold", advance=960)
    collection = _write_ttc(tmp_path / "collision.ttc", [regular, bold])
    font_manager.fontManager.addfont(str(standalone))
    resolved = resolve_font(str(collection), weight="bold")
    assert Path(resolved["original_source"]).resolve() == collection.resolve()
    assert resolved["collection_index"] == 1
    assert Path(resolved["file"]).suffix == ".ttf"
    assert Path(resolved["file"]).resolve() != standalone.resolve()
    extracted = FT2Font(resolved["file"])
    assert extracted.postscript_name == "JarvisCollision-Bold"
    assert Path(font_path(str(collection), "bold")).resolve() == Path(resolved["file"]).resolve()
    selected = text_metrics_mm("A", 12, str(collection), "bold")
    other = text_metrics_mm("A", 12, str(standalone), "normal")
    assert selected[0] != other[0]
    regular_face = resolve_font(str(collection), weight="normal")
    assert regular_face["collection_index"] == 0
    assert FT2Font(regular_face["file"]).postscript_name == "JarvisCollision-Regular"
    assert resolved["sha256"] != __import__("hashlib").sha256(Path(resolved["file"]).read_bytes()).hexdigest()


def test_managed_ttc_keeps_every_face_index(tmp_path):
    family = "Jarvis Managed Collection"
    regular = _write_face(tmp_path / "m-regular.ttf", family=family, weight=400, style="normal",
                          ps_name="JarvisManaged-Regular", advance=610)
    bold = _write_face(tmp_path / "m-bold.ttf", family=family, weight=700, style="normal",
                       ps_name="JarvisManaged-Bold", advance=880)
    collection = _write_ttc(tmp_path / "managed.ttc", [regular, bold])
    installed = install_file(collection)
    assert len(installed["installed"]) == 2
    regular_face = resolve_font(family, weight=400)
    bold_face = resolve_font(family, weight=700)
    assert regular_face["collection_index"] == 0
    assert bold_face["collection_index"] == 1
    assert Path(regular_face["original_source"]).resolve() == Path(bold_face["original_source"]).resolve()
    assert Path(regular_face["file"]).resolve() != Path(bold_face["file"]).resolve()
    from matplotlib.ft2font import FT2Font
    assert FT2Font(bold_face["file"]).postscript_name == "JarvisManaged-Bold"
    regular_id = next(item["id"] for item in read_registry()["faces"] if item.get("collection_index") == 0)
    removed = remove_face(regular_id, yes=True)
    assert removed["deleted"] is False
    assert removed["file_kept"] is True
    assert Path(bold_face["original_source"]).is_file()
    assert resolve_font(family, weight=700)["collection_index"] == 1


# deduplication


def test_identical_bytes_share_one_managed_file_and_orphans_are_invisible(tmp_path):
    family = "Jarvis Dedup"
    source = _write_face(tmp_path / "First.ttf", family=family, weight=400, style="normal",
                         ps_name="JarvisDedup-Regular", advance=600)
    copy = tmp_path / "Second.ttf"
    copy.write_bytes(source.read_bytes())
    first = install_file(source)
    second = install_file(copy)
    assert second["installed"] == []
    stored = [path for path in files_root().rglob("*") if path.is_file() and path.suffix == ".ttf"]
    assert len(stored) == 1
    record = next(item for item in read_registry()["faces"] if item["id"] == first["installed"][0])
    assert "Second.ttf" in record.get("original_filenames", [])
    from jarvisplot.fontsys.resolver import _search_filename
    assert _search_filename("Second.ttf").resolve() == stored[0].resolve()
    orphan_dir = files_root() / "orphan"
    orphan_dir.mkdir(parents=True)
    orphan = orphan_dir / "Second.ttf"
    orphan.write_bytes(source.read_bytes())
    assert _search_filename("Second.ttf").resolve() == stored[0].resolve()
    removed = remove_face(first["installed"][0], yes=True)
    assert removed["deleted"] is True
    assert not stored[0].exists()
    assert orphan.is_file()
    assert _search_filename("Second.ttf") is None
    from jarvisplot.report.fonts import _find
    assert _find("Second.ttf", (files_root(),)) is None


def test_failed_install_rolls_back_and_concurrent_updates_stay_consistent(tmp_path):
    family = "Jarvis Rollback"
    face = _write_face(tmp_path / "keep.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisRollback-Regular", advance=600)
    catalog = _catalog(tmp_path, "rollback", face, "Not The Real Family", 400)
    with pytest.raises(InstallError):
        install_standard(catalog=catalog)
    assert read_registry()["faces"] == []
    assert not any(files_root().rglob("*.ttf"))
    left = _write_face(tmp_path / "left.ttf", family="Jarvis Thread Left", weight=400, style="normal",
                       ps_name="JarvisThread-Left", advance=500)
    right = _write_face(tmp_path / "right.ttf", family="Jarvis Thread Right", weight=400, style="normal",
                        ps_name="JarvisThread-Right", advance=700)
    errors = []

    def _install(path):
        try:
            install_file(path)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_install, args=(path,)) for path in (left, right)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    families = {item["family"] for item in read_registry()["faces"]}
    assert families == {"Jarvis Thread Left", "Jarvis Thread Right"}


# cache invalidation


def test_alias_and_home_changes_drop_font_caches_only(tmp_path, monkeypatch):
    from jarvisplot.forest_text import font_path
    from jarvisplot.fontsys.registry import invalidate_caches
    from jarvisplot.utils.expression import compile_dataframe_expression

    compile_dataframe_expression("a > 1")
    remembered = compile_dataframe_expression.cache_info().currsize
    family_a = "Jarvis Cache A"
    family_b = "Jarvis Cache B"
    install_file(_write_face(tmp_path / "a.ttf", family=family_a, weight=400, style="normal",
                             ps_name="JarvisCache-A", advance=500))
    install_file(_write_face(tmp_path / "b.ttf", family=family_b, weight=400, style="normal",
                             ps_name="JarvisCache-B", advance=800))
    update_font_card("mono", family_a)
    try:
        first = font_path("@mono", "normal")
        assert font_path("@mono", "normal") == first
        update_font_card("mono", family_b)
        second = font_path("@mono", "normal")
        assert Path(second).resolve() != Path(first).resolve()
        assert resolve_font("@mono")["family"] == family_b
        assert compile_dataframe_expression.cache_info().currsize == remembered
        home = Path(os.environ["JARVIS_HOME"])
        other = tmp_path / "other-home"
        monkeypatch.setenv("JARVIS_HOME", str(other))
        with pytest.raises(ValueError):
            resolve_font(family_b)
        monkeypatch.setenv("JARVIS_HOME", str(home))
        assert resolve_font(family_b)["source"] == "managed"
        invalidate_caches()
        assert compile_dataframe_expression.cache_info().currsize == remembered
    finally:
        reset_font_card("mono")


# idempotent install


def test_standard_install_skips_archives_that_are_already_valid(tmp_path, monkeypatch):
    family = "Jarvis Offline"
    face = _write_face(tmp_path / "offline.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisOffline-Regular", advance=600)
    catalog = _catalog(tmp_path, "offline", face, family, 400)
    calls = {"count": 0}
    real = _fetch

    def counting(url, limit=64 * 1024 * 1024):
        calls["count"] += 1
        return real(url, limit)

    monkeypatch.setattr("jarvisplot.fontsys.installer._fetch", counting)
    first = install_standard(catalog=catalog)
    assert first["downloaded"] is True
    assert first["files"][0]["status"] == "installed"
    assert calls["count"] >= 1
    used = calls["count"]
    preview = install_standard(dry_run=True, catalog=catalog)
    assert preview["downloaded"] is False
    assert preview["files"][0]["status"] == "installed"
    assert preview["files"][0]["sha256"]
    assert preview["files"][0]["license"] == "OFL-1.1"
    assert preview["files"][0]["version"] == "1.0.0"
    second = install_standard(catalog=catalog)
    assert second["downloaded"] is False
    assert calls["count"] == used

    def refuse(url, limit=64 * 1024 * 1024):
        raise InstallError(f"offline: {url}")

    monkeypatch.setattr("jarvisplot.fontsys.installer._fetch", refuse)
    third = install_standard(catalog=catalog)
    assert third["downloaded"] is False
    assert resolve_font(family)["source"] == "managed"
    from jarvisplot.fontsys.installer import license_path
    assert license_path("offline").is_file()


def test_a_failed_download_leaves_the_existing_library(tmp_path):
    family = "Jarvis Kept"
    face = _write_face(tmp_path / "kept.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisKept-Regular", advance=600)
    catalog = _catalog(tmp_path, "kept", face, family, 400)
    install_standard(catalog=catalog)
    before = json.loads(Path(os.environ["JARVIS_HOME"]).joinpath("fonts/registry.json").read_text(encoding="utf-8"))
    missing = tmp_path / "absent.zip"
    extra = json.loads(catalog.read_text(encoding="utf-8"))
    extra["archives"].append({
        **extra["archives"][0],
        "id": "missing-archive",
        "url": missing.as_uri(),
        "sha256": "ab" * 32,
    })
    broken = tmp_path / "broken-catalog.json"
    broken.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(InstallError):
        install_standard(catalog=broken)
    after = json.loads(Path(os.environ["JARVIS_HOME"]).joinpath("fonts/registry.json").read_text(encoding="utf-8"))
    assert after == before
    assert resolve_font(family)["ok"] is True


# documents


def _custom_formats(folder: Path, font: str) -> str:
    """Copy the packaged catalog and replace the heading face alias."""
    import shutil

    from jarvisplot.report.resources import fixture_root

    packaged = Path(fixture_root()) / "report-components"
    cards = folder / "cards"
    cards.mkdir()
    for path in (packaged / "cards").glob("*.json"):
        shutil.copy(path, cards / path.name)
    heading = json.loads((cards / "heading_1.json").read_text(encoding="utf-8"))
    heading["style"]["font"] = font
    (cards / "heading_1.json").write_text(json.dumps(heading), encoding="utf-8")
    shutil.copy(packaged / "catalog.json", folder / "catalog.json")
    return "catalog.json"


def test_missing_custom_font_card_matches_report_validate(tmp_path):
    document = _report(tmp_path, fonts="missing-fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "Hello"},
    ])
    code, payload, _stderr = _fonts_json("check", str(document), "--strict")
    assert code == 2
    assert payload["ok"] is False
    assert payload["data"]["document_error"] is True
    assert any(item["code"] == "REPORT_MISSING_FILE" for item in payload["diagnostics"])
    report_code, report_payload, _report_err = _report_json("validate", str(document))
    assert report_code == 2
    assert any(item["code"] == "REPORT_MISSING_FILE" for item in report_payload["diagnostics"])


def test_custom_font_card_bindings_and_missing_filename(tmp_path):
    from jarvisplot.fonts import FontManager

    family = "Jarvis Custom Body"
    face = _write_face(tmp_path / "custom.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisCustom-Regular", advance=600)
    install_file(face)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card(family)), encoding="utf-8")
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "H"},
    ], formats=_custom_formats(tmp_path, "Body"))
    result = FontManager().check(document=document)
    assert result["ok"] is True
    assert result["document_error"] is False
    selected = {row["family"] for row in result["results"] if row.get("alias") == "Body" or family == row.get("requested_family")}
    assert family in selected or any(row.get("family") == family for row in result["results"])
    card.write_text(json.dumps(_binding_card("JarvisMissingFace.ttf")), encoding="utf-8")
    missing = FontManager().check(document=document)
    assert missing["document_error"] is False
    assert missing["ok"] is False
    code, _payload, _stderr = _fonts_json("check", str(document))
    assert code == 1


def test_nested_pages_live_figures_and_unused_styles(tmp_path):
    from jarvisplot.fonts import FontManager

    figure = tmp_path / "figure.yaml"
    figure.write_text(
        "Figures:\n"
        "  - name: rect\n"
        "    style: [publication_2x1, rect]\n"
        "  - name: unused\n"
        "    enable: false\n"
        "    frame:\n"
        "      ax:\n"
        "        title_params:\n"
        "          fontfamily: Jarvis Unused Missing Face\n",
        encoding="utf-8",
    )
    document = {
        "schema": "jarvisplot.report/flow-draft-3",
        "report_id": "nested-fonts",
        "title": "Nested",
        "frame": "@report/a4-reference-frame.json",
        "formats": "@report/report-components/catalog.json",
        "ruler": {"step": 5, "major": 25, "minor_length": 1.55, "major_length": 3.6},
        "sources": {
            "rect_artwork": {
                "kind": "publication_yaml", "card": "figure.yaml", "figure": "rect", "view": "artwork",
            },
        },
        "pages": [
            {"title": "First", "blocks": [
                {"cid": "H101", "type": "heading_1", "text": "First"},
                {"cid": "CL01", "type": "columns", "children": [
                    {"blocks": [{"cid": "FG01", "type": "figure", "source": "rect_artwork", "format": "figure"}]},
                ]},
            ]},
            {"title": "Second", "blocks": [
                {"cid": "H101", "type": "heading_1", "text": "Second"},
                {"cid": "CL01", "type": "columns", "children": [
                    {"blocks": [{"cid": "FG01", "type": "figure", "source": "rect_artwork", "format": "figure"}]},
                ]},
            ]},
        ],
    }
    path = tmp_path / "nested.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    result = FontManager().check(document=path)
    assert result["document_error"] is False
    locations = _locations(result)
    assert any(item.startswith("Page 1 /") and "H101" in item for item in locations)
    assert any(item.startswith("Page 2 /") and "H101" in item for item in locations)
    credit = [
        use for row in result["results"] for use in row["uses"]
        if use.get("component") == "CR01" and use.get("page") == 1 and use.get("field") == "line 1"
    ]
    assert credit
    assert "FG01" in credit[0]["component_path"] and "CR01" in credit[0]["component_path"]
    assert "Jarvis Unused Missing Face" not in json.dumps(result["results"])
    assert any(use.get("component") == "CR01" and use.get("page") == 2 for row in result["results"] for use in row["uses"])


def test_per_glyph_fallback_and_dynamic_text(tmp_path):
    from jarvisplot.fonts import FontManager

    primary = _write_face(tmp_path / "primary.ttf", family="Jarvis Primary", weight=400, style="normal",
                          ps_name="JarvisPrimary-Regular", advance=600, glyphs=_ASCII.replace("B", ""))
    fallback = _write_face(tmp_path / "JarvisFallback.ttf", family="Jarvis Fallback", weight=400, style="normal",
                           ps_name="JarvisFallback-Regular", advance=600)
    install_file(primary)
    install_file(fallback)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card("Jarvis Primary", fallbacks={"Body": "JarvisFallback.ttf"})), encoding="utf-8")
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "B"},
        {"cid": "H102", "type": "heading_1", "text": "Hello {name}"},
    ], formats=_custom_formats(tmp_path, "Body"))
    result = FontManager().check(document=document)
    heading = next(row for row in result["results"] if any(use.get("component") == "H101" for use in row["uses"]))
    assert heading.get("glyph_fallback") == "JarvisFallback.ttf"
    assert heading["status"] == "FALLBACK"
    assert heading["glyphs_missing"] == []
    assert heading["ok"] is True
    literal = next(use for use in heading["uses"] if use.get("component") == "H102")
    assert literal["dynamic"] is False
    assert literal["text"] == "Hello {name}"
    assert heading.get("unchecked") is not True
    strict = FontManager().check(document=document, strict=True)
    strict_heading = next(row for row in strict["results"] if any(use.get("component") == "H101" for use in row["uses"]))
    assert strict_heading["status"] == "FALLBACK"
    assert strict["ok"] is False


def test_empty_and_unsupported_documents_do_not_pass(tmp_path):
    from jarvisplot.fonts import FontManager

    empty = tmp_path / "empty.json"
    empty.write_text("{}\n", encoding="utf-8")
    blank = FontManager().check(document=empty)
    assert blank["ok"] is False and blank["document_error"] is True
    code, _payload, _stderr = _fonts_json("check", str(empty))
    assert code == 2
    unsupported = tmp_path / "old.json"
    unsupported.write_text(json.dumps({"schema": "jarvisplot.report/draft-1", "blocks": []}), encoding="utf-8")
    rejected = FontManager().check(document=unsupported)
    assert rejected["document_error"] is True
    assert any(item["code"] == "REPORT_UNSUPPORTED_SCHEMA" for item in rejected["diagnostics"])
    assert _fonts_json("check", str(unsupported))[0] == 2


def test_example_publication_documents_report_page_diagnostics():
    from jarvisplot.fonts import FontManager

    components = REPO_EXAMPLE / "components.json"
    standard = REPO_EXAMPLE / "standard.yaml"
    component_result = FontManager().check(document=components)
    assert component_result["document_error"] is False, component_result.get("diagnostics")
    locations = _locations(component_result)
    assert any("Page 1" in item and "H101" in item for item in locations)
    assert any("CR01" in item and "line 1" in item for item in locations)
    code, payload, _stderr = _fonts_json("check", str(components))
    assert code in {0, 1}
    assert payload["data"]["document_error"] is False
    human = _render_human("check", payload)
    assert "Page 1" in human
    figure = FontManager().check(document=standard)
    assert figure["document_error"] is False
    assert figure["uses"] > 0


# CLI


def test_cli_shows_face_ids_plans_and_document_diagnostics(tmp_path):
    family = "Jarvis CLI Face"
    face = _write_face(tmp_path / "cli.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisCLI-Regular", advance=600)
    installed = install_file(face)
    face_id = installed["installed"][0]
    code, listed, _stderr = _fonts_json("list", "--source", "managed")
    assert code == 0
    human = _render_human("list", listed)
    assert face_id in human
    assert "400" in human
    preview = install_standard(dry_run=True)
    plan = _render_human("install", {"ok": True, "data": preview, "error": None})
    assert "sha256" in plan or preview["files"][0]["sha256"][:12] in plan
    removal = remove_face(face_id, dry_run=True)
    removed_human = _render_human("remove", {"ok": True, "data": removal, "error": None})
    assert face_id in removed_human or removal["id"] == face_id
    code, resolved, _stderr = _fonts_json("resolve", "@mono", "--weight", "600")
    assert code == 0
    assert "status" in resolved["data"]
    hep = main(["fonts", "list", "--json"], prog="Jarvis plot")
    assert hep == 0


# semantic aliases


def test_packaged_components_follow_semantic_aliases_without_changing_geometry():
    rect = json.loads((ROOT / "jarvisplot/cards/publication/rect.json").read_text(encoding="utf-8"))
    components = rect["Publication"]["components"]
    assert components["FT01"]["settings"]["fontfamily"] == "@sans"
    assert components["FT01"]["settings"]["fontsize"] == 12
    lines = components["CR01"]["settings"]["lines"]
    assert [line["fontfamily"] for line in lines] == ["@mono", "@mono"]
    assert [line["fontsize"] for line in lines] == [7, 8]
    ternary = json.loads((ROOT / "jarvisplot/cards/publication/Ternary.json").read_text(encoding="utf-8"))
    assert ternary["Publication"]["components"]["TL01"]["settings"]["fontfamily"] == "@serif"
    assert ternary["Publication"]["components"]["TL01"]["settings"]["fontsize"] == 12
    from jarvisplot.web_style import apply_web_fonts
    frame = {"ax": {"title_params": {}, "ticks": {"both": {}}, "labels": {"x": {}}, "legend": {"prop": {}}}}
    apply_web_fonts(frame, ["DejaVu Sans"])
    assert frame["ax"]["title_params"]["fontfamily"][0] == "DejaVu Sans"


def test_changing_mono_updates_figure_report_and_flowchart(tmp_path):
    import matplotlib.pyplot as plt

    family = "Jarvis Brand Mono"
    face = _write_face(tmp_path / "brand.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisBrand-Regular", advance=640, glyphs="Jarvis")
    bold = _write_face(tmp_path / "brand-bold.ttf", family=family, weight=700, style="normal",
                       ps_name="JarvisBrand-Bold", advance=700, glyphs="Jarvis")
    semi = _write_face(tmp_path / "brand-semi.ttf", family=family, weight=600, style="normal",
                       ps_name="JarvisBrand-Semi", advance=660, glyphs="Jarvis")
    install_file(face)
    install_file(bold)
    install_file(semi)
    update_font_card("mono", family)
    try:
        figure = plt.figure()
        axes = figure.add_subplot(111)
        artist = axes.text(0.2, 0.2, "Jarvis", fontfamily="@mono")
        from jarvisplot.font_runtime import pin_figure_fonts
        pin_figure_fonts(figure)
        assert Path(artist.get_fontproperties().get_file()).resolve() == Path(resolve_font("@mono")["file"]).resolve()
        from jarvisplot.flowchart import _shared_font
        branded = _shared_font("@mono", "bold", 6.4)
        assert Path(branded.get_file()).resolve() == Path(resolve_font("@mono", weight="bold")["file"]).resolve()
        from jarvisplot.report.fonts import load_font_book
        book = load_font_book()
        assert Path(book.face("Reg").path).resolve() == Path(resolve_font("@mono")["file"]).resolve()
        assert Path(book.face("Semi").path).resolve() == Path(resolve_font("@mono", weight=600)["file"]).resolve()
        update_font_card("sans", "DejaVu Sans")
        assert resolve_font("@sans")["family"] == "DejaVu Sans"
        update_font_card("serif", "DejaVu Sans")
        assert resolve_font("@serif")["requested_family"] == "DejaVu Sans"
    finally:
        reset_font_card("mono")
        reset_font_card("sans")
        reset_font_card("serif")
        plt.close("all")


# extensibility


def test_renderer_adapter_registry_and_policy_cards():
    from jarvisplot.fontsys.policy import aliases, requirements_for

    class ProbeAdapter(FontAdapter):
        name = "probe"

        def compatibility(self, resolved):
            return {"compatible": True, "reason": "probe"}

    register_adapter(ProbeAdapter())
    clear_compatibility_cache()
    try:
        found = resolve_font("DejaVu Sans")
        assert found["renderers"]["probe"]["reason"] == "probe"
        assert set(aliases()) == {"sans", "serif", "mono", "body", "math"}
        assert [item["weight"] for item in requirements_for("mono")] == ["normal", 600, "bold"]
        direct = renderer_compatibility(found)
        assert direct["probe"]["compatible"] is True
    finally:
        _ADAPTERS.pop("probe", None)
        clear_compatibility_cache()
