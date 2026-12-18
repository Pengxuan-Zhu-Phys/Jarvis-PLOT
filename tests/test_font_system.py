"""Shared font aliases, managed library, validation, and CLI."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from jarvisplot.client import main
from jarvisplot.fonts import (
    FontCardError, FontManager, check_fonts, font_card_path, load_font_card,
    reset_font_card, resolve_font, update_font_card,
)
from jarvisplot.fontsys.installer import InstallError
from jarvisplot.verbs.fonts import _render_human


def _dejavu() -> Path:
    import matplotlib
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    assert path.is_file()
    return path


def _command(capsys, *arguments, expected=0):
    assert main(["fonts", *arguments, "--json"]) == expected
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert set(payload) == {"api_version", "kind", "ok", "data", "diagnostics", "error"}
    return payload


def test_aliases_resolve_and_a_global_change_is_shared():
    mono = resolve_font("@mono")
    assert mono["alias"] == "mono"
    assert mono["requested_family"] == "Fira Code"
    assert mono["status"] == "EXACT"
    assert Path(mono["file"]).is_file()
    sans = resolve_font("@sans")
    assert sans["requested_family"] == "Helvetica"
    assert sans["status"] in {"EXACT", "FALLBACK"}
    update_font_card("mono", "DejaVu Sans")
    changed = resolve_font("@mono")
    assert changed["family"] == "DejaVu Sans"
    assert changed["status"] == "EXACT"
    again = resolve_font("@mono", weight="bold")
    assert again["family"] == "DejaVu Sans"
    reset_font_card("mono")
    assert resolve_font("@mono")["requested_family"] == "Fira Code"


def test_schema_1_overrides_migrate_when_a_new_alias_is_set():
    path = font_card_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "schema_version": 1,
        "overrides": {"families": {"sans": "DejaVu Sans"}},
    }), encoding="utf-8")
    assert load_font_card()["families"]["sans"] == "DejaVu Sans"
    assert load_font_card()["families"]["mono"] == "Fira Code"
    update_font_card("body", "DejaVu Sans")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 2
    assert saved["overrides"]["families"]["sans"] == "DejaVu Sans"
    reset_font_card("body")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert "body" not in saved["overrides"].get("families", {})


def test_explicit_filename_is_not_substituted_and_unknown_families_fail():
    with pytest.raises(ValueError, match="unavailable"):
        resolve_font("JarvisMissingFace.ttf")
    with pytest.raises(ValueError, match="unavailable"):
        resolve_font("Jarvis intentionally missing family")
    with pytest.raises(FontCardError, match="Unknown font alias"):
        resolve_font("@display")


def test_strict_mode_rejects_a_declared_substitution(monkeypatch):
    from matplotlib import font_manager
    real = font_manager.findfont

    def hide_helvetica(prop, **kwargs):
        if prop.get_family()[0] == "Helvetica":
            raise ValueError("hidden")
        return real(prop, **kwargs)

    monkeypatch.setattr(font_manager, "findfont", hide_helvetica)
    default = resolve_font("@sans")
    assert default["status"] == "FALLBACK"
    assert default["ok"] is True
    assert default["family"] in {"Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"}
    strict = resolve_font("@sans", strict=True)
    assert strict["status"] == "FALLBACK"
    assert strict["ok"] is False

    def hide_body(prop, **kwargs):
        if prop.get_family()[0] in {"Arial", "Liberation Sans"}:
            raise ValueError("hidden")
        return real(prop, **kwargs)

    monkeypatch.setattr(font_manager, "findfont", hide_body)
    with pytest.raises(ValueError, match="unavailable"):
        resolve_font("@body")


def test_missing_weight_and_missing_glyph_are_reported():
    heavy = resolve_font("@mono", weight=1000)
    assert heavy["weight_ok"] is False
    assert heavy["status"] == "MISSING"
    assert heavy["ok"] is False
    missing = resolve_font("@mono", text="\U0001F600")
    assert missing["glyphs_missing"]
    assert missing["ok"] is False
    covered = resolve_font("@mono", text="Jarvis-HEP")
    assert covered["glyphs_missing"] == []
    assert covered["ok"] is True


def test_ttc_collection_index_matches_the_extracted_face():
    resolved = resolve_font("Helvetica", weight="bold")
    if Path(resolved["path"]).suffix.lower() == ".ttc":
        assert isinstance(resolved["collection_index"], int)
        assert Path(resolved["file"]).suffix.lower() == ".ttf"
        assert Path(resolved["file"]).is_file()
        assert resolved["sha256"]
    else:
        assert resolved["collection_index"] == 0
        assert Path(resolved["file"]).is_file()


def test_install_remove_duplicate_corrupt_and_cross_process(tmp_path):
    manager = FontManager()
    source = _dejavu()
    first = manager.install_file(source)
    assert first["installed"]
    face_id = first["installed"][0]
    second = manager.install_file(source)
    assert second["installed"] == []
    assert face_id in second["unchanged"]
    registry = Path(manager.paths()["registry"])
    assert registry.is_file()
    discovered = subprocess.run(
        [sys.executable, "-c",
         "import json; from jarvisplot.fonts import font_inventory; "
         "print(json.dumps(font_inventory(source='managed')))"],
        env=os.environ.copy(), capture_output=True, text=True, check=False,
    )
    assert discovered.returncode == 0, discovered.stderr
    payload = json.loads(discovered.stdout)
    assert any(row["id"] == face_id for row in payload["fonts"])
    from jarvisplot.forest_text import font_path
    font_path("DejaVu Sans", "normal")
    assert font_path.cache_info().currsize > 0
    dry = manager.remove(face_id, dry_run=True)
    assert dry["deleted"] is False
    assert registry.read_text(encoding="utf-8").count(face_id) == 1
    removed = manager.remove(face_id, yes=True)
    assert removed["deleted"] is True
    assert font_path.cache_info().currsize == 0
    assert face_id not in registry.read_text(encoding="utf-8")
    corrupt = tmp_path / "corrupt.ttf"
    corrupt.write_bytes(b"this is not a font")
    with pytest.raises(InstallError, match="not a usable"):
        manager.install_file(corrupt)
    assert face_id not in registry.read_text(encoding="utf-8")


def test_checksum_failure_keeps_the_previous_registry(tmp_path):
    manager = FontManager()
    source = _dejavu()
    installed = manager.install_file(source)
    face_id = installed["installed"][0]
    before = Path(manager.paths()["registry"]).read_bytes()
    blob = source.read_bytes()
    archive = tmp_path / "font.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("DejaVuSans.ttf", blob)
    license_path = tmp_path / "LICENSE"
    license_path.write_text("This font is licensed under the SIL Open Font License, Version 1.1.\n", encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "name": "fixture",
        "archives": [{
            "id": "fixture-dejavu",
            "url": archive.as_uri(),
            "sha256": "0" * 64,
            "format": "zip",
            "license_url": license_path.as_uri(),
            "license_sha256": hashlib.sha256(license_path.read_bytes()).hexdigest(),
            "files": [{
                "member": "DejaVuSans.ttf",
                "filename": "DejaVuSans.ttf",
                "sha256": hashlib.sha256(blob).hexdigest(),
                "family": "DejaVu Sans",
                "weight": 400,
                "style": "normal",
            }],
        }],
    }), encoding="utf-8")
    with pytest.raises(InstallError, match="Checksum mismatch"):
        manager.install_standard(catalog=catalog)
    assert Path(manager.paths()["registry"]).read_bytes() == before
    dry = manager.install_standard(dry_run=True, catalog=catalog)
    assert dry["downloaded"] is False
    assert Path(manager.paths()["registry"]).read_bytes() == before
    manager.remove(face_id, yes=True)


def test_check_reports_alias_status_and_pdf_compatibility_separately():
    result = check_fonts()
    aliases = {row.get("alias") for row in result["results"]}
    assert {"sans", "mono", "body", "math"} <= aliases
    mono = next(row for row in result["results"] if row.get("alias") == "mono" and row["weight"] == "normal")
    assert mono["status"] == "EXACT"
    assert mono["renderers"]["report"]["compatible"] is True
    assert "Matplotlib" not in (mono["renderers"]["report"]["reason"] or "")
    assert mono["sha256"]
    assert result["ok"] is True


def test_report_binding_uses_the_shared_face():
    from jarvisplot.report.fonts import load_font_book
    from jarvisplot.report.resources import fixture_root

    book = load_font_book(card=fixture_root() / "fonts.json")
    body = resolve_font("@body")
    semi = resolve_font("@mono", weight=600)
    assert Path(book.face("Body").path) == Path(body["file"])
    assert Path(book.face("Semi").path) == Path(semi["file"])
    assert "JPBody" in book.face("Body").registered


def test_cli_alias_list_resolve_and_help(capsys):
    listed = _command(capsys, "list")
    assert listed["data"]["view"] == "aliases"
    assert {row["alias"] for row in listed["data"]["aliases"]} == {"sans", "serif", "mono", "body", "math"}
    human = _render_human("list", listed)
    assert "Jarvis Fonts" in human
    assert "Alias" in human and "EXACT" in human
    resolved = _command(capsys, "resolve", "@mono", "--weight", "600", "--text", "Jarvis-HEP")
    assert resolved["data"]["status"] == "EXACT"
    assert resolved["data"]["glyphs_missing"] == []
    filtered = _command(capsys, "list", "--source", "bundled", "--filter", "DejaVu")
    assert filtered["data"]["view"] == "faces"
    assert filtered["data"]["fonts"]
    missing = _command(capsys, "remove", "sha256:" + "ab" * 32 + ":0", expected=1)
    assert missing["ok"] is False
    assert missing["error"]["type"] == "InstallError"
    from jarvisplot.verbs.fonts import build_parser
    rendered = build_parser("Jarvis plot fonts").format_help()
    assert "Jarvis plot fonts" in rendered
    assert "install" in rendered and "remove" in rendered


def test_hep_style_prog_reuses_the_same_parser():
    from jarvisplot.verbs.fonts import build_parser
    help_text = build_parser("Jarvis plot fonts").format_help()
    assert "Jarvis plot fonts install standard" in help_text
    assert main(["fonts", "show", "title", "--json"], prog="Jarvis plot") == 0
