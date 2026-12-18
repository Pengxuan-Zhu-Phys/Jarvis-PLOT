"""The public font manager other Jarvis projects can import."""
from __future__ import annotations

from pathlib import Path

from .card import (
    font_card_path,
    font_card_payload,
    load_font_card,
    reset_font_card,
    update_font_card,
)
from .documents import check_document
from .installer import install_file, install_standard, remove_face
from .inventory import font_inventory
from .registry import register_managed
from .resolver import resolve_font
from .validator import check_fonts


class FontManager:
    """Shared card, registry, resolver, installer, and validator.

    Renderer adapters stay behind ``check`` and ``resolve``. Callers do not
    shell out to the ``jplot`` CLI.
    """

    def card(self, recommended: bool = False) -> dict:
        return font_card_payload(recommended=recommended)

    def load(self, recommended: bool = False) -> dict:
        return load_font_card(recommended=recommended)

    def resolve(self, family: str, weight="normal", style: str = "normal", *,
                text: str | None = None, strict: bool = False) -> dict:
        return resolve_font(family, weight, style, text=text, strict=strict)

    def list_aliases(self) -> list[dict]:
        return font_inventory()["aliases"]

    def inventory(self, query: str | None = None, refresh: bool = False, *,
                  source: str | None = None, used_by: str | None = None, all_faces: bool = False) -> dict:
        return font_inventory(query, refresh, source=source, used_by=used_by, all_faces=all_faces)

    def check(self, *, strict: bool = False, used_by: str | None = None,
              document: str | Path | None = None) -> dict:
        if document is not None:
            return check_document(document, strict=strict, used_by=used_by)
        return check_fonts(strict=strict, used_by=used_by)

    def install_standard(self, *, dry_run: bool = False, catalog: Path | None = None) -> dict:
        return install_standard(dry_run=dry_run, catalog=catalog)

    def install_file(self, path: str | Path, *, dry_run: bool = False) -> dict:
        return install_file(path, dry_run=dry_run)

    def remove(self, face_id: str, *, dry_run: bool = False, yes: bool = False, interactive: bool = False) -> dict:
        return remove_face(face_id, dry_run=dry_run, yes=yes, interactive=interactive)

    def set(self, path: str, value) -> dict:
        return update_font_card(path, value)

    def reset(self, path: str | None = None) -> dict:
        return reset_font_card(path)

    def register_managed(self) -> list[str]:
        return register_managed()

    @staticmethod
    def paths() -> dict:
        from .installer import catalog_path
        from .registry import files_root, registry_path

        return {
            "config": str(font_card_path()),
            "registry": str(registry_path()),
            "files": str(files_root()),
            "catalog": str(catalog_path()),
        }
