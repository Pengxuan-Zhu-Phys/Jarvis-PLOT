"""Discover system, bundled, and Jarvis-managed faces."""
from __future__ import annotations

from pathlib import Path

from .adapters import renderer_compatibility
from .card import load_font_card
from .policy import aliases, renderers_for, requirements_for
from .registry import classify_source, read_registry, register_managed, stored_path
from .resolver import resolve_font


def font_inventory(query: str | None = None, refresh: bool = False, *, source: str | None = None,
                   used_by: str | None = None, all_faces: bool = False) -> dict:
    import matplotlib
    from matplotlib import font_manager

    if refresh:
        from .epoch import bump_font_epoch
        from .registry import _rebuild_font_manager, clear_registration
        from ..forest_text import font_path

        bump_font_epoch()
        _rebuild_font_manager()
        font_path.cache_clear()
        clear_registration()
    register_managed()
    from .faces import extract_face
    from .registry import added_font_paths

    managed_rows = []
    managed_paths = set(added_font_paths())
    seen_ids = set()
    for record in read_registry()["faces"]:
        face_id = record.get("id")
        if not face_id or face_id in seen_ids:
            continue
        try:
            path = stored_path(record)
        except ValueError:
            continue
        if not path.is_file():
            continue
        seen_ids.add(face_id)
        resolved = str(path.resolve())
        managed_paths.add(resolved)
        index = int(record.get("collection_index") or 0)
        try:
            usable = extract_face(path, index)
        except (OSError, ValueError):
            usable = resolved
        managed_paths.add(str(Path(usable).resolve()))
        family = str(record.get("family") or Path(resolved).stem)
        if query is not None and query.casefold() not in family.casefold():
            continue
        if source is not None and source != "managed":
            continue
        managed_rows.append({
            "family": family,
            "path": resolved,
            "style": record.get("style") or "normal",
            "weight": str(record.get("weight", 400)),
            "actual_weight": record.get("weight", 400),
            "actual_style": record.get("style") or "normal",
            "source": "managed",
            "id": face_id,
            "sha256": record.get("sha256"),
            "ps_name": record.get("ps_name"),
            "version": record.get("version"),
            "collection_index": index,
            "renderers": renderer_compatibility({
                "file": usable,
                "sha256": record.get("sha256"),
                "collection_index": index,
            }),
        })
    rows = []
    seen = set()
    for font in font_manager.fontManager.ttflist:
        path = str(Path(font.fname).resolve())
        if path in managed_paths:
            continue
        key = (font.name, path, font.style, str(font.weight))
        if key in seen:
            continue
        seen.add(key)
        if query is not None and query.casefold() not in font.name.casefold():
            continue
        origin = classify_source(Path(path))
        if origin == "managed":
            continue
        if source is not None and origin != source:
            continue
        rows.append({
            "family": font.name,
            "path": path,
            "style": font.style,
            "weight": str(font.weight),
            "actual_weight": font.weight,
            "actual_style": font.style,
            "source": origin,
            "id": None,
            "sha256": None,
            "ps_name": None,
            "version": None,
            "collection_index": None,
            "renderers": None,
        })
    rows.extend(managed_rows)
    rows.sort(key=lambda item: (item["family"].casefold(), item["path"], item["style"], item["weight"]))
    aliases = _alias_rows(query=query, used_by=used_by)
    faces = bool(all_faces or query or source)
    return {
        "fonts": rows,
        "count": len(rows),
        "refreshed": refresh,
        "cache_dir": matplotlib.get_cachedir(),
        "aliases": aliases,
        "view": "faces" if faces else "aliases",
        "source": source,
        "used_by": used_by,
    }


_STATUS_RANK = {"EXACT": 0, "FALLBACK": 1, "SUBSTITUTED": 2, "MISSING": 3}


def _worse(left: str, right: str) -> str:
    return left if _STATUS_RANK.get(left, 3) >= _STATUS_RANK.get(right, 3) else right


def _alias_rows(*, query: str | None, used_by: str | None) -> list[dict]:
    card = load_font_card()
    requested_of = {
        "sans": card["families"]["sans"],
        "serif": card["families"]["serif"],
        "mono": card["families"]["mono"],
        "body": card["families"]["body"],
        "math": card["math"]["fontset"],
    }
    rows = []
    for alias in aliases():
        requested = requested_of.get(alias, alias)
        renderers = list(renderers_for(alias))
        if used_by is not None and used_by not in renderers:
            continue
        if query is not None and query.casefold() not in alias.casefold() and query.casefold() not in str(requested).casefold():
            continue
        requirements = []
        status = "EXACT"
        selected = None
        source = None
        file = None
        reason = None
        ok = True
        for spec in requirements_for(alias):
            weight = spec.get("weight", "normal")
            style = spec.get("style", "normal")
            try:
                found = resolve_font(f"@{alias}", weight=weight, style=style)
            except ValueError as exc:
                found = {
                    "status": "MISSING", "ok": False, "family": None, "file": None,
                    "source": None, "reason": str(exc), "actual_weight": None, "actual_style": style,
                }
            requirements.append({
                "weight": weight,
                "style": style,
                "status": found.get("status"),
                "actual_weight": found.get("actual_weight"),
                "actual_style": found.get("actual_style"),
                "file": found.get("file"),
                "reason": found.get("reason"),
                "ok": found.get("ok", False),
            })
            status = _worse(status, found.get("status") or "MISSING")
            ok = ok and bool(found.get("ok"))
            if selected is None or weight in {"normal", "regular", 400}:
                selected = found.get("family")
                source = found.get("source")
                file = found.get("file")
            if found.get("status") != "EXACT" and reason is None:
                reason = found.get("reason")
        rows.append({
            "alias": alias,
            "requested": requested,
            "selected": selected,
            "status": status,
            "file": file,
            "source": source,
            "reason": reason,
            "renderers": renderers,
            "requirements": requirements,
            "ok": ok,
        })
    return rows
