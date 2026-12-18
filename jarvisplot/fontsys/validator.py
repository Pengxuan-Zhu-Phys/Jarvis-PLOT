"""Default and strict font validation for the shared card and for documents."""
from __future__ import annotations

from .adapters import renderer_compatibility
from .card import font_card_path, load_font_card, resolve_role, ROLES
from .policy import aliases, math_family, renderers_for, requirements_for, sample_for
from .resolver import resolve_font


def _row_from_resolution(resolved: dict, roles: list[str]) -> dict:
    compatible = resolved.get("renderers") or renderer_compatibility(resolved)
    row = {**resolved, "available": True, "roles": roles, "renderers": compatible}
    if resolved.get("status") == "MISSING" or resolved.get("glyphs_missing") or not resolved.get("weight_ok", True) or not resolved.get("style_ok", True):
        if resolved.get("status") != "SUBSTITUTED":
            row["available"] = resolved.get("status") in {"EXACT", "FALLBACK", "SUBSTITUTED"} and not resolved.get("glyphs_missing")
            if resolved.get("status") == "MISSING" or resolved.get("glyphs_missing") or resolved.get("weight_ok") is False or resolved.get("style_ok") is False:
                row["available"] = False
                row["error"] = resolved.get("reason") or "The requested face is incomplete."
    return row


def _missing_row(family: str, weight, style: str, roles: list[str], message: str, alias: str | None) -> dict:
    return {
        "requested_family": family,
        "family": None,
        "weight": weight,
        "style": style,
        "available": False,
        "roles": roles,
        "error": message,
        "fallback": False,
        "fallback_reason": None,
        "status": "MISSING",
        "reason": message,
        "alias": alias,
        "ok": False,
        "weight_ok": False,
        "style_ok": False,
        "renderers": {
            "figure": {"compatible": False, "reason": "No font file was selected."},
            "report": {"compatible": False, "reason": "No font file was selected."},
            "flowchart": {"compatible": False, "reason": "No font file was selected."},
        },
    }


def _required_renderers(row: dict, used_by: str | None) -> tuple[str, ...]:
    if used_by:
        return (used_by,)
    named = []
    for item in row.get("uses") or []:
        if isinstance(item, dict) and item.get("renderer"):
            named.append(item["renderer"])
    # A document use names the renderer that will draw it. Do not also demand
    # every renderer that happens to use the same alias in the default policy.
    if named:
        return tuple(dict.fromkeys(named))
    alias = row.get("alias")
    if alias:
        named.extend(renderers_for(str(alias).lstrip("@")))
    if not named:
        roles = row.get("roles") or []
        if any(str(role).startswith("@") for role in roles):
            for role in roles:
                if str(role).startswith("@"):
                    named.extend(renderers_for(str(role)[1:]))
        elif roles:
            named.append("figure")
    return tuple(dict.fromkeys(named))


def _accept(row: dict, strict: bool, used_by: str | None = None) -> bool:
    """One acceptance policy. A usable file does not hide a failed resolution."""
    from .decision import evaluate_resolution

    glyph_fallback = bool(row.get("glyph_fallback"))
    required = _required_renderers(row, used_by)
    if not required:
        return evaluate_resolution(row, strict=strict, glyph_fallback=glyph_fallback).accepted
    return all(
        evaluate_resolution(
            row, renderer=name, strict=strict, glyph_fallback=glyph_fallback,
        ).accepted
        for name in required
    )


def check_fonts(strict: bool = False, used_by: str | None = None) -> dict:
    from .registry import read_registry

    read_registry()  # Corrupt input must fail before per-face resolution.
    card = load_font_card()
    requests: dict[tuple, list[str]] = {}
    for role in ROLES:
        settings = resolve_role(role, card)
        key = (settings["family"], settings["weight"], settings["style"], None, "figure")
        requests.setdefault(key, []).append(role)
    math_name = math_family(card["math"]["fontset"])
    requests.setdefault((math_name, "normal", "normal", None, "figure"), []).append("math")
    for alias in aliases():
        if used_by is not None and used_by not in renderers_for(alias):
            continue
        for spec in requirements_for(alias):
            key = (f"@{alias}", spec.get("weight", "normal"), spec.get("style", "normal"), alias, None)
            requests.setdefault(key, []).append(f"@{alias}")
    if used_by is not None:
        requests = {
            key: roles for key, roles in requests.items()
            if key[3] is not None or used_by == "figure"
        }
    results = []
    for (family, weight, style, alias, renderer), roles in requests.items():
        sample = sample_for(alias) if alias else None
        try:
            resolved = resolve_font(family, weight, style, text=sample, strict=strict)
            row = _row_from_resolution(resolved, roles)
        except ValueError as exc:
            row = _missing_row(family, weight, style, roles, str(exc), alias)
        if alias:
            row["alias"] = alias
        row["uses"] = [{"alias": alias, "roles": list(roles), "renderer": renderer, "weight": weight, "style": style}]
        results.append(row)
    return {
        "ok": all(_accept(row, strict, used_by) for row in results),
        "strict": strict,
        "results": results,
        "user_path": str(font_card_path()),
        "math_fontset": card["math"]["fontset"],
        "used_by": used_by,
    }
