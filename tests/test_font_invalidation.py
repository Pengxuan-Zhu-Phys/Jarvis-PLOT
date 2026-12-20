"""Font cache invalidation, render-local reuse and command-line error handling."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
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


def _dejavu(name: str) -> Path:
    import matplotlib

    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name
    if not path.is_file():
        pytest.skip(f"Matplotlib does not ship {name}")
    return path


def _one_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    payload, end = decoder.raw_decode(text)
    assert text[end:].strip() == "", text[end:end + 200]
    assert isinstance(payload, dict)
    return payload


def _spawn(arguments: list[str], prog: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    env.setdefault("MPLCONFIGDIR", str(Path(env["JARVIS_HOME"]) / "mpl"))
    # Exercise installed console entry points where available. An isolated
    # source checkout may only provide the underlying library entry point.
    command = prog.split()
    if shutil.which(command[0]):
        return subprocess.run(
            [*command, *arguments], env=env, cwd=str(ROOT),
            capture_output=True, text=True, check=False,
        )
    code = textwrap.dedent(
        f"""
        import sys
        from jarvisplot.client import main
        raise SystemExit(main({arguments!r}, prog={prog!r}))
        """
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_public_resolver_sees_replacement_and_deletion(tmp_path):
    """The required sequence: exact regular, bold replacement, then deletion."""
    from jarvisplot.fonts import resolve_font

    target = tmp_path / "DejaVuSans.ttf"
    shutil.copyfile(_dejavu("DejaVuSans.ttf"), target)
    first = resolve_font(str(target), weight=400, strict=True)
    assert first["status"] == "EXACT"
    assert first["ok"] is True
    assert first["actual_weight"] == 400
    assert "identity" not in first
    regular_sha = first["sha256"]

    staged = tmp_path / "DejaVuSans-Bold.ttf"
    shutil.copyfile(_dejavu("DejaVuSans-Bold.ttf"), staged)
    os.replace(staged, target)
    second = resolve_font(str(target), weight=400, strict=True)
    assert second["status"] != "EXACT"
    assert second["ok"] is False
    assert second["sha256"] != regular_sha
    assert second["actual_weight"] == 700
    assert second["sha256"] != first["sha256"]

    target.unlink()
    with pytest.raises(ValueError, match="unavailable"):
        resolve_font(str(target), weight=400, strict=True)


def test_in_place_rewrite_is_not_reused(tmp_path):
    from jarvisplot.fonts import resolve_font

    target = tmp_path / "Face.ttf"
    target.write_bytes(_dejavu("DejaVuSans.ttf").read_bytes())
    first = resolve_font(str(target), weight=400, strict=True)
    assert first["status"] == "EXACT"
    target.write_bytes(_dejavu("DejaVuSans-Bold.ttf").read_bytes())
    second = resolve_font(str(target), weight=400, strict=True)
    assert second["ok"] is False
    assert second["sha256"] != first["sha256"]
    assert second["actual_weight"] == 700


def test_replaced_collection_and_missing_extract_are_rebuilt(tmp_path):
    from jarvisplot.fonts import resolve_font

    regular = _write_face(
        tmp_path / "regular.ttf", family="Jarvis Fixture Collection", weight=400, style="normal",
        ps_name="JarvisFixtureCollection-Regular", advance=600,
    )
    bold = _write_face(
        tmp_path / "bold.ttf", family="Jarvis Fixture Collection", weight=700, style="normal",
        ps_name="JarvisFixtureCollection-Bold", advance=640,
    )
    other = _write_face(
        tmp_path / "other.ttf", family="Jarvis Fixture Collection", weight=400, style="normal",
        ps_name="JarvisFixtureCollection-Other", advance=700,
    )
    source = _write_ttc(tmp_path / "faces.ttc", [regular, bold])
    first = resolve_font(str(source), weight=400, strict=True)
    assert first["status"] == "EXACT"
    assert first["collection_index"] == 0
    extracted = Path(first["file"])
    assert extracted.is_file()
    assert extracted.resolve() != source.resolve()
    extracted.unlink()
    restored = resolve_font(str(source), weight=400, strict=True)
    assert restored["status"] == "EXACT"
    assert Path(restored["file"]).is_file()
    assert restored["sha256"] == first["sha256"]
    # An existing but overwritten extraction also needs reconstruction.
    shutil.copyfile(bold, extracted)
    corrected = resolve_font(str(source), weight=400, strict=True)
    from fontTools.ttLib import TTFont
    with TTFont(corrected["file"]) as font:
        assert font["OS/2"].usWeightClass == 400

    replacement = _write_ttc(tmp_path / "replacement.ttc", [other, bold])
    os.replace(replacement, source)
    changed = resolve_font(str(source), weight=400, strict=True)
    assert changed["sha256"] != first["sha256"]
    assert changed["status"] == "EXACT"
    assert Path(changed["file"]).is_file()
    assert changed["file"] != first["file"]


def test_managed_alias_home_and_adapter_changes_are_visible(tmp_path):
    from jarvisplot.fonts import reset_font_card, resolve_font, update_font_card
    from jarvisplot.fontsys.adapters import MatplotlibFontAdapter, register_adapter
    from jarvisplot.fontsys.installer import install_file, remove_face
    from jarvisplot.fontsys.resolver import _RESOLVE
    from jarvisplot.utils.expression import compile_dataframe_expression

    compile_dataframe_expression("x + 1")
    expression = compile_dataframe_expression.cache_info()
    face = _write_face(
        tmp_path / "managed.ttf", family="Jarvis Fixture Managed", weight=400, style="normal",
        ps_name="JarvisFixtureManaged-Regular", advance=600,
    )
    installed = install_file(face)
    found = resolve_font("Jarvis Fixture Managed", weight=400, strict=True)
    assert found["status"] == "EXACT"
    remove_face(installed["installed"][0], yes=True)
    try:
        removed = resolve_font("Jarvis Fixture Managed", weight=400, strict=True)
    except ValueError as exc:
        assert "unavailable" in str(exc).casefold()
    else:
        assert removed["status"] != "EXACT"
        assert removed["ok"] is False

    update_font_card("families.mono", "DejaVu Sans")
    try:
        changed = resolve_font("@mono", strict=True)
        assert changed["family"] == "DejaVu Sans"
        assert changed["status"] == "EXACT"
    finally:
        reset_font_card("families.mono")
    restored = resolve_font("@mono", weight=600, strict=True)
    assert restored["requested_family"] == "Fira Code"
    assert restored["status"] == "EXACT"
    assert restored["actual_weight"] == 600

    home = Path(os.environ["JARVIS_HOME"])
    private = _write_face(
        tmp_path / "private.ttf", family="Jarvis Fixture Private", weight=400, style="normal",
        ps_name="JarvisFixturePrivate-Regular", advance=600,
    )
    install_file(private)
    assert resolve_font("Jarvis Fixture Private", weight=400, strict=True)["status"] == "EXACT"
    other = tmp_path / "other-home"
    other.mkdir()
    os.environ["JARVIS_HOME"] = str(other)
    try:
        try:
            switched = resolve_font("Jarvis Fixture Private", weight=400, strict=True)
        except ValueError:
            switched = {"status": "MISSING", "ok": False}
        assert switched["status"] != "EXACT"
    finally:
        os.environ["JARVIS_HOME"] = str(home)
    assert resolve_font("Jarvis Fixture Private", weight=400, strict=True)["status"] == "EXACT"

    before = len(_RESOLVE)
    assert before > 0
    register_adapter(MatplotlibFontAdapter())
    assert _RESOLVE == {}
    assert resolve_font("DejaVu Sans", strict=True)["status"] == "EXACT"
    after = compile_dataframe_expression.cache_info()
    assert after.currsize == expression.currsize
    assert after.misses == expression.misses


def test_one_render_resolves_a_repeated_face_once():
    from matplotlib import pyplot as plt

    from jarvisplot.font_runtime import pin_figure_fonts
    from jarvisplot.fontsys.stats import reset_stats, snapshot

    figure = plt.figure()
    axis = figure.add_subplot(111)
    for _ in range(80):
        axis.text(0.2, 0.2, "Sample", fontfamily="DejaVu Sans", fontweight="regular")
    reset_stats()
    pin_figure_fonts(figure)
    plt.close(figure)
    counted = snapshot()["font_resolution_count"]
    assert 1 <= counted < 15


def test_weight_600_names_available_weights_and_bold_oblique_only():
    from jarvisplot.fonts import resolve_font

    try:
        italic = resolve_font("Helvetica", weight=600, style="italic", strict=True)
    except ValueError as exc:
        if "unavailable" in str(exc).casefold():
            pytest.skip("Helvetica is not installed")
        raise
    if italic["family"] != "Helvetica":
        # On Linux, Helvetica usually resolves via Liberation Sans. Never give
        # advice about a face in the system Helvetica collection in that case.
        assert italic["ok"] is False
        assert "Bold Oblique" not in italic["reason"]
        return
    assert italic["ok"] is False
    assert italic["status"] != "EXACT"
    reason = italic["reason"]
    assert "600" in reason
    assert "available italic weights:" in reason
    assert "700" in reason
    assert "Bold Oblique" in reason
    assert "Use weight 700 for Bold Oblique." in reason
    light = resolve_font("Helvetica", weight=250, style="normal", strict=True)
    assert light["ok"] is False
    assert "Use weight 700" not in (light.get("reason") or "")
    mono = resolve_font("@mono", weight=600, strict=True)
    assert mono["status"] == "EXACT"
    assert mono["actual_weight"] == 600


def test_malformed_document_and_registry_exit_2_for_both_entry_points(tmp_path):
    from jarvisplot.fontsys.registry import registry_path

    document = tmp_path / "schema-list.json"
    document.write_text(json.dumps({"schema": [], "pages": []}), encoding="utf-8")
    before_document = document.read_bytes()
    registry = registry_path()
    registry.parent.mkdir(parents=True, exist_ok=True)
    before_registry = json.dumps({"schema_version": 1, "faces": [None]}).encode()
    encoded = tmp_path / "encoded.json"
    encoded.write_bytes(b"\xff\xfe not utf-8")

    for prog in ("jplot", "Jarvis plot"):
        registry.unlink(missing_ok=True)
        checked = _spawn(["fonts", "check", str(document), "--json"], prog)
        assert checked.returncode == 2, (prog, checked.returncode, checked.stderr)
        payload = _one_json(checked.stdout)
        assert payload["api_version"] == 1
        assert payload["kind"] == "fonts.check"
        assert payload["ok"] is False
        assert payload["diagnostics"]
        assert any(item.get("hint") for item in payload["diagnostics"])
        assert "Traceback" not in checked.stderr
        assert "Traceback" not in checked.stdout
        assert document.read_bytes() == before_document

        assert not registry.exists()
        registry.write_bytes(before_registry)
        invalid = _spawn(["fonts", "check", "--json"], prog)
        assert invalid.returncode == 2
        assert _one_json(invalid.stdout)["error"]["type"] == "FontDataError"
        assert "Traceback" not in invalid.stderr
        listed = _spawn(["fonts", "list", "--json"], prog)
        assert listed.returncode == 2, (prog, listed.returncode, listed.stderr)
        inventory = _one_json(listed.stdout)
        assert inventory["kind"] == "fonts.list"
        assert inventory["ok"] is False
        assert inventory["error"]["type"] == "FontDataError"
        blob = json.dumps(inventory)
        assert "not modified" in blob
        assert "hint" in blob
        assert "Traceback" not in listed.stderr
        assert registry.read_bytes() == before_registry

        registry.unlink()
        encoded_check = _spawn(["fonts", "check", str(encoded), "--json"], prog)
        assert encoded_check.returncode == 2
        encoded_payload = _one_json(encoded_check.stdout)
        assert encoded_payload["ok"] is False
        assert encoded_payload["diagnostics"]
        assert "Traceback" not in encoded_check.stderr


def test_metric_cache_sees_new_face_at_same_path(tmp_path):
    from jarvisplot.forest_text import text_metrics_mm

    def write(advance):
        return _write_face(tmp_path / "Measure.ttf", family="Fixture Metric", weight=400, style="normal",
                           ps_name="FixtureMetric", advance=advance)

    path = write(400)
    before = text_metrics_mm("AAA", 12, str(path), 400)
    write(850)
    after = text_metrics_mm("AAA", 12, str(path), 400)
    assert after[0] > 1.8 * before[0]


def test_registry_record_validation(tmp_path):
    from jarvisplot.fontsys.registry import FontDataError, _validate_registry

    digest = "a" * 64
    face = dict(id=f"sha256:{digest}:0", sha256=digest, stored="files/a.ttf",
                family="Example", weight=400, collection_index=0)
    for faces in ([face, face], [dict(face, original_filenames=[{}])],
                  [dict(face, stored="../a.ttf")], [dict(face, collection_index=False)],
                  [dict(face, weight=None)], [dict(face, sha256="b" * 64)]):
        with pytest.raises(FontDataError):
            _validate_registry(dict(schema_version=1, faces=faces), tmp_path / "registry.json")


def test_invalid_nested_figure_font(tmp_path):
    from jarvisplot.fonts import FontManager

    path = tmp_path / "bad.yaml"
    for frame in ('[]', '{ax: {fontfamily: [null]}}', '{ax: {fontfamily: "DejaVu Sans", fontweight: []}}'):
        path.write_text("Figures:\n  - name: test\n    frame: " + frame, encoding="utf-8")
        check = FontManager().check(document=path)
        assert check["document_error"] and not check["ok"]


def test_layer_release_keeps_source_accounting_without_full_gc_per_small_layer(monkeypatch):
    from types import SimpleNamespace
    from jarvisplot.Figure import layer_runtime

    collected = []
    consumed = []
    monkeypatch.setattr(layer_runtime, "gc", SimpleNamespace(collect=lambda: collected.append(True)))
    context = SimpleNamespace(consume=lambda ref: consumed.append(ref) or 0)
    fig = SimpleNamespace(context=context)
    for rows in (41, 100_000):
        layer = {"data": SimpleNamespace(shape=(rows, 2)), "data_loaded": True, "source_refs": ["scan"]}
        layer_runtime.release_layer_runtime_data(fig, layer)
        assert layer["data"] is None and not layer["data_loaded"]
    assert consumed == ["scan", "scan"]
    assert collected == [True]


def test_legacy_generic_sans_is_independent_of_the_jarvis_alias():
    from jarvisplot.font_runtime import _expand_aliases
    from jarvisplot.fonts import reset_font_card, update_font_card

    update_font_card("families.sans", "DejaVu Serif")
    try:
        style = {"labelfontfamily": "sans", "fontfamily": "@sans"}
        _expand_aliases(style)
        assert style == {"labelfontfamily": "sans-serif", "fontfamily": "DejaVu Serif"}
    finally:
        reset_font_card("families.sans")


def test_report_reuses_card_and_unscaled_glyphs_only_within_one_build(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import jarvisplot.report.api as api

    real = api.load_font_book
    calls = []

    def load(card=None):
        calls.append(card)
        return real()

    monkeypatch.setattr(api, "load_font_book", load)
    doc = SimpleNamespace(source=str(tmp_path / "book.json"), font_card="fonts.json")
    books = {}
    book = api._fonts_for(doc, books)
    assert api._fonts_for(doc, books) is book
    small = book.outline("Body", 6, "AAA A")
    assert len(book._metrics.glyph_metrics) == 2
    assert book.outline("Body", 12, "AAA A") == pytest.approx(tuple(2 * x for x in small))
    assert len(book._metrics.glyph_metrics) == 2
    doc.font_card = "other.json"
    assert api._fonts_for(doc, books) is not book
    assert api._fonts_for(doc, {}) is not books[tmp_path / "other.json"]
    assert calls == [tmp_path / name for name in ("fonts.json", "other.json", "other.json")]


def test_running_resolver_sees_external_card_edits():
    from jarvisplot.fonts import load_font_card, resolve_font, update_font_card

    update_font_card("families.mono", "DejaVu Sans Mono")
    assert resolve_font("@mono")["family"] == "DejaVu Sans Mono"
    for edit, expected in (("update_font_card('families.mono', 'DejaVu Serif')", "DejaVu Serif"),
                           ("update_font_card('families.mono', 'DejaVu Sans Mono')", "DejaVu Sans Mono")):
        subprocess.run([sys.executable, "-c", "from jarvisplot.fonts import update_font_card; " + edit],
                       cwd=ROOT, check=True)
        assert load_font_card()["families"]["mono"] == expected
        assert resolve_font("@mono")["family"] == expected
