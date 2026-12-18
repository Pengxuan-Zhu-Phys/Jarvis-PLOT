"""Font-card, renderer, collection and command-line contracts."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("font_integration_cases", ROOT / "tests" / "test_font_integration.py")
_FIXTURES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FIXTURES)
_write_face = _FIXTURES._write_face
_write_ttc = _FIXTURES._write_ttc
_binding_card = _FIXTURES._binding_card
_report = _FIXTURES._report
_custom_formats = _FIXTURES._custom_formats


def _codes(payload: dict) -> set[str]:
    found = set()
    for item in payload.get("diagnostics") or []:
        if isinstance(item, dict) and item.get("code"):
            found.add(item["code"])
    return found


def _body_file(result: dict) -> str | None:
    for row in result.get("results") or []:
        if row.get("alias") == "Body" or any(
            use.get("requested_font") == "Body" for use in row.get("uses") or []
        ):
            return row.get("file")
    return None


def _run_fonts(*arguments, prog="jplot"):
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from jarvisplot.client import main

    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(["fonts", *arguments, "--json"], prog=prog)
    text = stdout.getvalue()
    payload = json.loads(text) if text.strip() else {}
    return code, payload, stderr.getvalue()


def test_filename_card_does_not_invent_weight_400(tmp_path):
    from jarvisplot.fonts import FontManager
    from jarvisplot.report.font_prepare import prepare_font_card
    from jarvisplot.report.fonts import load_font_book
    from jarvisplot.report.resources import fixture_root

    card = fixture_root() / "fonts-fira.json"
    prepared = prepare_font_card(card)
    document = _report(tmp_path, fonts="@report/fonts-fira.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "Hello"},
    ])
    checked = FontManager().check(document=document)
    if prepared.diagnostics:
        assert checked["ok"] is False
        assert _codes(checked) == {item.code for item in prepared.diagnostics}
        with pytest.raises(Exception) as raised:
            load_font_book(card=card)
        assert prepared.diagnostics[0].code in str(raised.value)
        return
    title = prepared.face("Title")
    assert title is not None
    assert title.status == "EXACT"
    assert Path(title.path).name == "FiraCode-SemiBold.ttf"
    assert "400" not in (title.reason or "")
    book = load_font_book(card=card)
    assert Path(book.face("Title").path).resolve() == Path(title.path).resolve()
    assert Path(book.face("Body").path).resolve() == Path(prepared.face("Body").path).resolve()
    selected = next(row for row in checked["results"] if row.get("alias") == "Title")
    assert Path(selected["file"]).resolve() == Path(title.path).resolve()
    assert checked["ok"] is True
    strict = FontManager().check(document=document, strict=True)
    assert strict["ok"] is True
    assert next(row for row in strict["results"] if row.get("alias") == "Title")["status"] == "EXACT"


def test_declared_alternative_agrees_and_strict_rejects_it(tmp_path):
    from jarvisplot.fontsys.installer import install_file
    from jarvisplot.fontsys.registry import read_registry
    from jarvisplot.fonts import FontManager
    from jarvisplot.report.diagnostics import ReportFailure
    from jarvisplot.report.font_prepare import prepare_font_card
    from jarvisplot.report.fonts import load_font_book

    face = _write_face(tmp_path / "alt.ttf", family="Jarvis Alternative", weight=600, style="normal",
                       ps_name="JarvisAlternative-Semi", advance=640)
    install_file(face)
    filename = next(item["filename"] for item in read_registry()["faces"])
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps({
        "schema": "jarvisplot.report-fonts/draft-1",
        "faces": {alias: filename for alias in ("Title", "Body", "Semi", "Reg")},
        "alternatives": {},
    }), encoding="utf-8")
    data = json.loads(card.read_text(encoding="utf-8"))
    data["faces"]["Body"] = "MissingPrimary.ttf"
    data["alternatives"] = {"MissingPrimary.ttf": filename}
    card.write_text(json.dumps(data), encoding="utf-8")
    prepared = prepare_font_card(card)
    assert not prepared.diagnostics
    assert prepared.face("Body").status == "FALLBACK"
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "Hello"},
    ], formats=_custom_formats(tmp_path, "Body"))
    checked = FontManager().check(document=document)
    assert checked["document_error"] is False
    assert Path(_body_file(checked)).resolve() == Path(prepared.face("Body").path).resolve()
    assert Path(load_font_book(card=card).face("Body").path).resolve() == Path(prepared.face("Body").path).resolve()
    body = next(row for row in checked["results"] if row.get("alias") == "Body")
    assert body["status"] == "FALLBACK"
    assert checked["ok"] is True
    strict = FontManager().check(document=document, strict=True)
    assert strict["ok"] is False
    assert next(row for row in strict["results"] if row.get("alias") == "Body")["status"] == "FALLBACK"


def test_unused_fallback_and_unknown_field_fail_both_paths(tmp_path):
    from jarvisplot.fontsys.installer import install_file
    from jarvisplot.fonts import FontManager
    from jarvisplot.report.diagnostics import ReportFailure
    from jarvisplot.report.font_prepare import prepare_font_card
    from jarvisplot.report.fonts import load_font_book

    family = "Jarvis Fallback Probe"
    face = _write_face(tmp_path / "primary.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisFallbackProbe-Regular", advance=600)
    install_file(face)
    card = tmp_path / "fonts.json"
    payload = _binding_card(family, fallbacks={"Body": "MissingFallback.ttf"})
    card.write_text(json.dumps(payload), encoding="utf-8")
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "Hello"},
    ], formats=_custom_formats(tmp_path, "Body"))
    prepared = prepare_font_card(card)
    checked = FontManager().check(document=document)
    assert "REPORT_FONT_MISSING" in {item.code for item in prepared.diagnostics}
    assert "REPORT_FONT_MISSING" in _codes(checked)
    assert checked["ok"] is False and checked["document_error"] is False
    with pytest.raises(ReportFailure) as raised:
        load_font_book(card=card)
    assert raised.value.diagnostics[0].code == "REPORT_FONT_MISSING"
    payload["bonus"] = True
    card.write_text(json.dumps(payload), encoding="utf-8")
    prepared = prepare_font_card(card)
    checked = FontManager().check(document=document)
    assert "REPORT_INVALID_FIELD" in {item.code for item in prepared.diagnostics}
    assert "REPORT_INVALID_FIELD" in _codes(checked)
    with pytest.raises(ReportFailure) as raised:
        load_font_book(card=card)
    assert any(item.code == "REPORT_INVALID_FIELD" for item in raised.value.diagnostics)


def test_literal_braces_still_check_static_glyphs(tmp_path):
    from jarvisplot.fontsys.installer import install_file
    from jarvisplot.fonts import FontManager
    from jarvisplot.report.diagnostics import ReportFailure
    from jarvisplot.report.fonts import load_font_book

    family = "Jarvis Brace Glyph"
    face = _write_face(tmp_path / "ascii.ttf", family=family, weight=400, style="normal",
                       ps_name="JarvisBrace-Regular", advance=600)
    install_file(face)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card(family)), encoding="utf-8")
    text = "Hello {x} \U0001D6FC"
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": text},
    ], formats=_custom_formats(tmp_path, "Body"))
    checked = FontManager().check(document=document)
    assert checked["document_error"] is False
    body = next(row for row in checked["results"] if any(use.get("component") == "H101" for use in row["uses"]))
    assert body["ok"] is False
    assert any("1D6FC" in token for token in body.get("glyphs_missing") or [])
    use = next(item for item in body["uses"] if item.get("component") == "H101")
    assert use["dynamic"] is False
    assert use["text"] == text
    book = load_font_book(card=card)
    with pytest.raises(ReportFailure) as raised:
        book.runs(text, "Body")
    assert raised.value.diagnostics[0].code == "REPORT_GLYPH_MISSING"
    assert "1D6FC" in raised.value.diagnostics[0].message


def test_undeclared_weight_is_rejected_by_every_renderer(tmp_path):
    from matplotlib import pyplot as plt
    from jarvisplot.flowchart import _shared_font
    from jarvisplot.font_runtime import pin_figure_fonts
    from jarvisplot.fonts import FontManager, FontResolutionError, resolve_font
    from jarvisplot.report.diagnostics import ReportFailure
    from jarvisplot.report.fonts import load_font_book

    resolved = resolve_font("DejaVu Sans", weight=450)
    assert resolved["status"] == "MISSING"
    assert resolved["ok"] is False
    figure = plt.figure()
    axis = figure.add_subplot(111)
    artist = axis.text(0.2, 0.2, "Hello", fontfamily="DejaVu Sans", fontweight=450)
    sentinel = tmp_path / "kept.pdf"
    sentinel.write_bytes(b"%PDF-1.4\n%sentinel\n")
    before = sentinel.read_bytes()
    with pytest.raises(FontResolutionError):
        pin_figure_fonts(figure)
    assert sentinel.read_bytes() == before
    assert artist.get_fontproperties().get_file() is None
    plt.close(figure)
    with pytest.raises(FontResolutionError):
        _shared_font("DejaVu Sans", 450, 12)
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card("DejaVu Sans", weight=450)), encoding="utf-8")
    with pytest.raises(ReportFailure) as raised:
        load_font_book(card=card)
    assert raised.value.diagnostics[0].code == "REPORT_FONT_MISSING"
    document = _report(tmp_path, fonts="fonts.json", blocks=[
        {"cid": "H101", "type": "heading_1", "text": "Hello"},
    ])
    checked = FontManager().check(document=document)
    assert checked["ok"] is False
    semi = resolve_font("DejaVu Sans", weight=600)
    assert semi["status"] == "MISSING" and semi["ok"] is False


def test_family_fallback_is_visible_and_strict_rejects_it(monkeypatch):
    from jarvisplot.fonts import evaluate_resolution, require_face, resolve_font

    real = __import__("jarvisplot.fontsys.resolver", fromlist=["fallbacks_for"]).fallbacks_for

    def chain(family):
        if family == "Jarvis Absent Chain":
            return ("Jarvis Absent Chain", "DejaVu Sans")
        return real(family)

    monkeypatch.setattr("jarvisplot.fontsys.resolver.fallbacks_for", chain)
    found = resolve_font("Jarvis Absent Chain")
    assert found["status"] == "FALLBACK"
    assert found["ok"] is True
    assert found["family"] == "DejaVu Sans"
    strict = resolve_font("Jarvis Absent Chain", strict=True)
    assert strict["status"] == "FALLBACK" and strict["ok"] is False
    decision = evaluate_resolution(found, renderer="figure", strict=True)
    assert decision.accepted is False and decision.status == "FALLBACK"
    pinned = require_face("Jarvis Absent Chain", renderer="figure")
    assert pinned["status"] == "FALLBACK"


def test_figure_cff_is_independent_of_report_embedding(tmp_path):
    from jarvisplot.fonts import FontManager, check_fonts, reset_font_card, update_font_card
    from jarvisplot.report.diagnostics import ReportFailure
    from jarvisplot.report.fonts import load_font_book
    from jarvisplot.fontsys.installer import install_file

    family = "Jarvis Figure CFF"
    face = _write_face(tmp_path / "figure.otf", family=family, weight=400, style="normal",
                       ps_name="JarvisFigureCFF-Regular", advance=600, cff=True)
    install_file(face)
    figure = tmp_path / "figure.yaml"
    figure.write_text(textwrap.dedent(f"""
        Figures:
          - name: one
            frame:
              ax:
                title_params:
                  fontfamily: {family}
                  text: Hello
    """), encoding="utf-8")
    plain = FontManager().check(document=figure)
    filtered = FontManager().check(document=figure, used_by="figure")
    assert plain["document_error"] is False and filtered["document_error"] is False
    assert plain["ok"] is True and filtered["ok"] is True
    card = tmp_path / "fonts.json"
    card.write_text(json.dumps(_binding_card(family)), encoding="utf-8")
    with pytest.raises(ReportFailure):
        load_font_book(card=card)
    update_font_card("body", family)
    try:
        assert check_fonts(used_by="figure")["ok"] is True
        assert check_fonts()["ok"] is False
        assert FontManager().check(document=figure)["ok"] is True
    finally:
        reset_font_card("body")


def test_adapter_registration_is_independent_of_custom_adapters(tmp_path):
    script = tmp_path / "adapters.py"
    font = _write_face(tmp_path / "cff.otf", family="Jarvis Adapter CFF", weight=400, style="normal",
                       ps_name="JarvisAdapterCFF-Regular", advance=600, cff=True)
    script.write_text(textwrap.dedent(f"""
        import os
        os.environ.setdefault("MPLBACKEND", "Agg")
        from jarvisplot.fontsys.adapters import (
            AdapterRegistrationError, FontAdapter, adapters, compatibility_for,
            register_adapter, renderer_compatibility, _ADAPTERS, _COMPAT,
        )
        from jarvisplot.fontsys.decision import evaluate_resolution

        class Custom(FontAdapter):
            name = "custom"
            def compatibility(self, resolved):
                return {{"compatible": True, "reason": None}}

        class Other(FontAdapter):
            name = "figure"
            def compatibility(self, resolved):
                return {{"compatible": True, "reason": "replaced"}}

        register_adapter(Custom())
        names = [item.name for item in adapters()]
        assert names[:3] == ["figure", "report", "flowchart"], names
        assert "custom" in names
        payload = {{"file": {str(font)!r}, "path": {str(font)!r}, "status": "EXACT", "sha256": "abc", "collection_index": 0}}
        probed = renderer_compatibility(payload)
        assert probed["report"]["compatible"] is False
        assert probed["custom"]["compatible"] is True
        assert _COMPAT
        register_adapter(Custom())
        assert not _COMPAT
        try:
            register_adapter(Other())
        except AdapterRegistrationError:
            pass
        else:
            raise SystemExit("duplicate figure adapter was accepted")
        del _ADAPTERS["report"]
        missing = compatibility_for("report", payload)
        assert missing.get("missing_adapter") is True
        decision = evaluate_resolution(
            {{"status": "EXACT", "file": payload["file"], "weight_ok": True, "style_ok": True, "renderers": {{}}}},
            renderer="report",
        )
        assert decision.accepted is False
        print("ok")
    """), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().endswith("ok")


def test_adapter_init_is_safe_across_threads(tmp_path):
    script = tmp_path / "threads.py"
    script.write_text(textwrap.dedent("""
        import os
        os.environ.setdefault("MPLBACKEND", "Agg")
        import threading
        from jarvisplot.fontsys.adapters import FontAdapter, adapters, register_adapter

        class Custom(FontAdapter):
            name = "custom"
            def compatibility(self, resolved):
                return {"compatible": True, "reason": None}

        errors = []
        def work():
            try:
                register_adapter(Custom())
                names = [item.name for item in adapters()]
                if names[:3] != ["figure", "report", "flowchart"] or "custom" not in names:
                    errors.append(names)
            except Exception as exc:
                errors.append(repr(exc))
        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise SystemExit(str(errors))
        print("ok")
    """), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def _collection(tmp_path: Path, family: str, ps_regular: str, ps_bold: str):
    regular = _write_face(tmp_path / f"{ps_regular}.ttf", family=family, weight=400, style="normal",
                          ps_name=ps_regular, advance=600)
    bold = _write_face(tmp_path / f"{ps_bold}.ttf", family=family, weight=700, style="normal",
                       ps_name=ps_bold, advance=800)
    return _write_ttc(tmp_path / f"{family}.ttc", [regular, bold])


def test_collection_faces_are_independent(tmp_path):
    from jarvisplot.fonts import font_inventory, resolve_font
    from jarvisplot.fontsys.installer import install_file, remove_face
    from jarvisplot.fontsys.registry import read_registry

    family = "Jarvis Collection Faces"
    collection = _collection(tmp_path, family, "JarvisCollection-Regular", "JarvisCollection-Bold")
    other = _write_face(tmp_path / "other.ttf", family=family, weight=400, style="normal",
                        ps_name="JarvisCollection-System", advance=500)
    from matplotlib import font_manager
    installed = install_file(collection)
    assert len(installed["installed"]) == 2
    again = install_file(collection)
    assert len(read_registry()["faces"]) == 2
    assert again["unchanged"]
    listed = [row for row in font_inventory(source="managed")["fonts"] if row["family"] == family]
    assert len(listed) == 2
    assert {row["collection_index"] for row in listed} == {0, 1}
    assert {row["actual_weight"] for row in listed} == {400, 700}
    assert resolve_font(family, weight=400)["status"] == "EXACT"
    assert resolve_font(family, weight=700)["collection_index"] == 1
    regular_id = next(row["id"] for row in listed if row["collection_index"] == 0)
    removed = remove_face(regular_id, yes=True)
    assert removed["deleted"] is False and removed["file_kept"] is True
    bold_rows = [row for row in font_inventory(source="managed")["fonts"] if row["family"] == family]
    assert len(bold_rows) == 1
    assert bold_rows[0]["collection_index"] == 1
    assert bold_rows[0]["actual_weight"] == 700
    missing = resolve_font(family, weight=400)
    assert missing["status"] != "EXACT" and missing["ok"] is False
    assert resolve_font(family, weight=700)["status"] == "EXACT"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        from jarvisplot.fonts import resolve_font
        regular = resolve_font({family!r}, weight=400)
        bold = resolve_font({family!r}, weight=700)
        assert regular["status"] != "EXACT" and regular["ok"] is False, regular
        assert bold["status"] == "EXACT" and bold["collection_index"] == 1, bold
        print("ok")
    """)], env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    font_manager.fontManager.addfont(str(other))
    from jarvisplot.fontsys.resolver import clear_resolution_cache
    clear_resolution_cache()
    independent = resolve_font(family, weight=400)
    assert independent["status"] == "EXACT"
    assert Path(independent["original_source"]).resolve() == other.resolve()
    install_file(collection)
    restored = [row for row in font_inventory(source="managed")["fonts"] if row["family"] == family]
    assert {row["collection_index"] for row in restored} == {0, 1}
    for row in list(read_registry()["faces"]):
        remove_face(row["id"], yes=True)
    assert read_registry()["faces"] == []
    from jarvisplot.fontsys.registry import files_root
    assert not any(files_root().rglob("*.ttc"))


def test_collection_can_hold_distinct_families_and_postscript_names(tmp_path):
    from jarvisplot.fonts import font_inventory, resolve_font
    from jarvisplot.fontsys.installer import install_file

    first = _write_face(tmp_path / "one.ttf", family="Jarvis Multi A", weight=400, style="normal",
                        ps_name="JarvisMultiA-Regular", advance=600)
    second = _write_face(tmp_path / "two.ttf", family="Jarvis Multi B", weight=700, style="normal",
                         ps_name="JarvisMultiB-Bold", advance=700)
    same_a = _write_face(tmp_path / "same-a.ttf", family="Jarvis Same Family", weight=400, style="normal",
                         ps_name="JarvisSame-One", advance=610)
    same_b = _write_face(tmp_path / "same-b.ttf", family="Jarvis Same Family", weight=400, style="normal",
                         ps_name="JarvisSame-Two", advance=720)
    install_file(_write_ttc(tmp_path / "multi.ttc", [first, second]))
    install_file(_write_ttc(tmp_path / "same.ttc", [same_a, same_b]))
    rows = font_inventory(source="managed")["fonts"]
    assert {row["family"] for row in rows if row["family"].startswith("Jarvis Multi")} == {"Jarvis Multi A", "Jarvis Multi B"}
    twins = [row for row in rows if row["family"] == "Jarvis Same Family"]
    assert len(twins) == 2
    assert {row["ps_name"] for row in twins} == {"JarvisSame-One", "JarvisSame-Two"}
    assert {row["collection_index"] for row in twins} == {0, 1}
    assert resolve_font("Jarvis Multi B", weight=700)["status"] == "EXACT"


def test_concurrent_install_and_remove(tmp_path):
    import threading
    from jarvisplot.fontsys.installer import install_file, remove_face
    from jarvisplot.fontsys.registry import read_registry

    left = _write_face(tmp_path / "left.ttf", family="Jarvis Thread Left", weight=400, style="normal",
                       ps_name="JarvisThread-Left", advance=600)
    right = _write_face(tmp_path / "right.ttf", family="Jarvis Thread Right", weight=400, style="normal",
                        ps_name="JarvisThread-Right", advance=640)
    errors = []

    def install(path):
        try:
            install_file(path)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=install, args=(path,)) for path in (left, right)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    faces = read_registry()["faces"]
    assert {item["family"] for item in faces} == {"Jarvis Thread Left", "Jarvis Thread Right"}
    victim = next(item["id"] for item in faces if item["family"] == "Jarvis Thread Left")

    def drop():
        try:
            remove_face(victim, yes=True)
        except Exception as exc:
            errors.append(exc)

    extra = _write_face(tmp_path / "extra.ttf", family="Jarvis Thread Extra", weight=400, style="normal",
                        ps_name="JarvisThread-Extra", advance=660)
    workers = [threading.Thread(target=drop), threading.Thread(target=install, args=(extra,))]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    assert not errors
    remaining = {item["family"] for item in read_registry()["faces"]}
    assert "Jarvis Thread Left" not in remaining
    assert "Jarvis Thread Right" in remaining
    assert "Jarvis Thread Extra" in remaining


def test_invalid_documents_return_json_and_exit_2(tmp_path):
    missing_frame = tmp_path / "malformed.json"
    missing_frame.write_text(json.dumps({
        "schema": "jarvisplot.report/flow-draft-3",
        "pages": [],
    }), encoding="utf-8")
    missing_formats = tmp_path / "formats.json"
    missing_formats.write_text(json.dumps({
        "schema": "jarvisplot.report/flow-draft-3",
        "report_id": "x", "title": "T", "frame": "frame.json", "ruler": {},
        "sources": {}, "pages": [{"title": "One", "blocks": [{"cid": "H101", "type": "heading_1", "text": "A"}]}],
    }), encoding="utf-8")
    bad_type = tmp_path / "type.json"
    bad_type.write_text(json.dumps({
        "schema": "jarvisplot.report/flow-draft-3",
        "report_id": "x", "title": "T", "frame": 1, "formats": "catalog.json",
        "ruler": {"step": 5, "major": 25, "minor_length": 1.55, "major_length": 3.6},
        "sources": {}, "pages": [{"title": "One", "blocks": [{"cid": "H101", "type": "heading_1", "text": "A"}]}],
    }), encoding="utf-8")
    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{", encoding="utf-8")
    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text(":\n  - [", encoding="utf-8")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"schema": "jarvisplot.report/flow-draft-1", "blocks": []}), encoding="utf-8")
    absent = tmp_path / "no-such.json"
    cases = (missing_frame, missing_formats, bad_type, broken_json, broken_yaml, old, absent)
    for prog in ("jplot", "Jarvis plot"):
        for path in cases:
            code, payload, stderr = _run_fonts("check", str(path), prog=prog)
            assert code == 2, (prog, path.name, code, stderr)
            assert payload.get("api_version") == 1
            assert payload.get("ok") is False
            assert stderr == "" or "Traceback" not in stderr
            blob = json.dumps(payload)
            assert "diagnostics" in blob or "error" in blob
            assert "hint" in blob or payload.get("error", {}).get("message")


def test_corrupt_registry_and_bad_overrides_exit_2(tmp_path):
    from jarvisplot.fontsys.registry import registry_path

    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{", encoding="utf-8")
    for prog in ("jplot", "Jarvis plot"):
        code, payload, stderr = _run_fonts("list", prog=prog)
        assert code == 2, (prog, code, payload, stderr)
        assert payload["ok"] is False
        assert payload["error"]["type"] == "FontDataError"
        assert "Traceback" not in stderr
        code, payload, _stderr = _run_fonts("set", "families.nope", "DejaVu Sans", prog=prog)
        assert code == 2
        assert payload["error"]["type"] == "UsageError"
        code, payload, _stderr = _run_fonts("set", "roles.title.size_pt", "[1]", prog=prog)
        assert code == 2
        assert payload["error"]["type"] == "UsageError"
