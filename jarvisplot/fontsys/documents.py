"""Font preflight for report JSON and figure YAML.

The checker uses the report loader's card resolution and the figure style
resolver. It does not run data generators and it does not write a PDF.
"""
from __future__ import annotations

from pathlib import Path

from .card import FontCardUsageError
from .faces import glyphs_missing
from .resolver import resolve_font
from .validator import _accept, _missing_row, _row_from_resolution

def _with_hints(items: list[dict]) -> list[dict]:
    hinted = []
    for item in items:
        if item.get("hint"):
            hinted.append(item)
            continue
        pointer = item.get("pointer") or "the document"
        hinted.append({
            **item,
            "hint": f"Correct {pointer} and run the font check again.",
        })
    return hinted


def _document_error(document: Path, code: str, message: str, *, diagnostics: list | None = None,
                    hint: str | None = None) -> dict:
    items = diagnostics or [{
        "code": code,
        "message": message,
        "source": str(document),
        "hint": hint or "Fix the document and run the font check again.",
    }]
    return {
        "ok": False,
        "document_error": True,
        "strict": False,
        "document": str(document),
        "message": message,
        "diagnostics": items,
        "results": [],
        "uses": 0,
        "math_fontset": None,
        "user_path": None,
    }


def _load(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        return yaml.safe_load(text), text
    import json
    return json.loads(text), text


def _still_missing(path: Path, text: str, index: int, missing: list[str]) -> list[str]:
    covered = set(glyphs_missing(path, text, index))
    return [token for token in missing if token in covered]


def _use_view(item: dict, row: dict) -> dict:
    renderer = "report" if item.get("kind") == "report-alias" else "figure"
    return {
        "document": item.get("document"),
        "page": item.get("page"),
        "component": item.get("component"),
        "component_path": item.get("component_path"),
        "source_card": item.get("source_card"),
        "field": item.get("field"),
        "requested_font": item.get("requested_font"),
        "selected_font": row.get("family"),
        "text": item.get("text"),
        "dynamic": bool(item.get("dynamic")),
        "renderer": renderer,
        "location": _location(item),
    }


def _static_sample(items: list[dict]) -> str | None:
    parts = [item["text"] for item in items if isinstance(item.get("text"), str)]
    if not parts:
        return None
    return "".join(parts)


def _apply_decision(row: dict, *, renderer: str, strict: bool, glyph_fallback: bool) -> dict:
    from .decision import evaluate_resolution

    decision = evaluate_resolution(row, renderer=renderer, strict=strict, glyph_fallback=glyph_fallback)
    row["status"] = decision.status
    row["ok"] = decision.accepted
    row["available"] = decision.accepted
    row["reason"] = decision.reason
    if decision.compatibility is not None:
        renderers = dict(row.get("renderers") or {})
        renderers[renderer] = decision.compatibility
        row["renderers"] = renderers
    if not decision.accepted:
        row["error"] = decision.reason or "The requested face is not acceptable."
    return row


def _row_from_prepared(face, items: list[dict], *, fallback, strict: bool) -> dict:
    sample = _static_sample(items)
    missing: list[str] = []
    glyph_fallback = False
    if sample is not None:
        missing = glyphs_missing(Path(face.path), sample, int(face.collection_index or 0))
        if missing and fallback is not None:
            missing = _still_missing(Path(fallback.path), sample, int(fallback.collection_index or 0), missing)
            if not missing:
                glyph_fallback = True
    status = "FALLBACK" if glyph_fallback or face.status == "FALLBACK" else face.status
    if missing:
        status = "MISSING"
    reason = face.reason
    if glyph_fallback and fallback is not None:
        reason = f"Glyphs missing from the primary face are covered by {fallback.requested}."
    elif missing:
        reason = f"{Path(face.path).name} has no glyph for {', '.join(missing)}"
    row = {
        "requested_family": face.requested or face.alias,
        "family": face.family,
        "file": face.path,
        "usable_file": face.path,
        "path": face.path,
        "weight": face.weight,
        "style": face.style,
        "actual_weight": face.weight if isinstance(face.weight, int) else None,
        "actual_style": face.style,
        "status": status,
        "reason": reason,
        "ok": status in {"EXACT", "FALLBACK", "SUBSTITUTED"} and not missing,
        "weight_ok": bool(face.weight_ok) and not missing,
        "style_ok": bool(face.style_ok),
        "glyphs_missing": missing,
        "glyphs_checked": sample is not None,
        "unchecked": sample is None,
        "available": status in {"EXACT", "FALLBACK", "SUBSTITUTED"} and not missing,
        "fallback": face.status == "FALLBACK" or glyph_fallback,
        "fallback_reason": reason if face.status == "FALLBACK" or glyph_fallback else None,
        "glyph_fallback": fallback.requested if glyph_fallback and fallback is not None else None,
        "sha256": face.sha256,
        "collection_index": face.collection_index,
        "roles": [item.get("component") or face.alias for item in items],
        "alias": face.alias,
        "renderers": {},
    }
    row = _apply_decision(row, renderer="report", strict=strict, glyph_fallback=glyph_fallback)
    row["uses"] = [_use_view(item, row) for item in items]
    return row


def _validation_failure(document: Path, diagnostics: list[dict], *, strict: bool, uses: int) -> dict:
    return {
        "ok": False,
        "document_error": False,
        "strict": strict,
        "document": str(document),
        "message": diagnostics[0]["message"] if diagnostics else "The font card was rejected.",
        "diagnostics": diagnostics,
        "results": [],
        "uses": uses,
        "math_fontset": None,
        "user_path": None,
    }


def check_document(path: str | Path, *, strict: bool = False, used_by: str | None = None) -> dict:
    document = Path(path).expanduser()
    if not document.is_file():
        raise FontCardUsageError(
            f"Font check cannot read {document}. Pass a report JSON card or a figure YAML file."
        )
    import yaml
    try:
        data, text = _load(document)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _document_error(document, "FONT_DOCUMENT_INVALID", f"Cannot parse {document}: {exc}")
    if text.strip() == "" or data in (None, {}, []):
        return _document_error(document, "FONT_DOCUMENT_EMPTY", "The document is empty.")
    from ..report.diagnostics import ReportFailure
    from ..report.font_usage import collect_font_uses

    try:
        uses, _font_card, font_path = collect_font_uses(document, data)
    except UnicodeError as exc:
        return _document_error(document, "FONT_DOCUMENT_INVALID", f"Invalid document encoding: {exc}")
    except ReportFailure as exc:
        return _document_error(
            document,
            exc.diagnostics[0].code,
            exc.diagnostics[0].message,
            diagnostics=_with_hints(exc.to_list()),
        )
    if not uses:
        return _document_error(
            document,
            "FONT_DOCUMENT_EMPTY",
            "No font requests were found. An empty or unrecognized document does not pass.",
        )
    from .registry import read_registry

    read_registry()
    selected = list(uses)
    if used_by == "figure":
        selected = [use for use in selected if use.get("kind") != "report-alias"]
    elif used_by == "report":
        selected = [
            use for use in selected
            if use.get("kind") == "report-alias" or str(use.get("requested_font", "")).startswith("@")
        ]
    report_uses = [use for use in selected if use.get("kind") == "report-alias"]
    prepared_card = None
    if font_path is not None and report_uses and used_by != "figure":
        from ..report.font_prepare import prepare_font_card

        prepared_card = prepare_font_card(font_path)
        if prepared_card.diagnostics:
            return _validation_failure(
                document,
                _with_hints([item.to_dict() for item in prepared_card.diagnostics]),
                strict=strict,
                uses=len(selected),
            )
    from ..font_runtime import figure_family

    grouped: dict[tuple, list[dict]] = {}
    for use in selected:
        if use.get("kind") == "report-alias" and prepared_card is not None:
            key = ("report", use["requested_font"])
        else:
            key = ("family", use["requested_font"], str(use.get("weight", "normal")), str(use.get("style", "normal")))
        grouped.setdefault(key, []).append(use)
    results = []
    for key, items in grouped.items():
        if key[0] == "report" and prepared_card is not None:
            face = prepared_card.face(key[1])
            if face is None:
                row = _missing_row(
                    key[1], "normal", "normal",
                    [item.get("component") or key[1] for item in items],
                    f"Alias {key[1]} is not bound by the font card.",
                    key[1],
                )
                row["uses"] = [_use_view(item, row) for item in items]
                results.append(row)
                continue
            results.append(_row_from_prepared(
                face, items, fallback=prepared_card.fallback(key[1]), strict=strict,
            ))
            continue
        family, weight, style = key[1], items[0].get("weight", "normal"), items[0].get("style", "normal")
        sample = _static_sample(items)
        renderer = "report" if items[0].get("kind") == "report-alias" else "figure"
        if renderer == "figure":
            family = figure_family(family)
        if used_by in {"figure", "report", "flowchart"}:
            renderer = used_by
        try:
            resolved = resolve_font(
                family, weight, style, text=sample, strict=strict,
                renderers=(renderer,),
            )
            row = _row_from_resolution(resolved, [item.get("component") or family for item in items])
        except FontCardUsageError as exc:
            return _document_error(document, "REPORT_INVALID_FIELD", str(exc))
        except ValueError as exc:
            row = _missing_row(
                family, weight, style,
                [item.get("component") or family for item in items],
                str(exc), None,
            )
        if sample is None:
            row["glyphs_checked"] = False
            row["glyphs_missing"] = []
            row["unchecked"] = True
        else:
            row["unchecked"] = False
        row = _apply_decision(row, renderer=renderer, strict=strict, glyph_fallback=bool(row.get("glyph_fallback")))
        row["uses"] = [_use_view(item, row) for item in items]
        results.append(row)
    return {
        "ok": all(_accept(row, strict, used_by) for row in results) if results else False,
        "strict": strict,
        "document": str(document),
        "document_error": False,
        "diagnostics": [],
        "results": results,
        "uses": len(selected),
        "math_fontset": None,
        "user_path": None,
    }


def _location(item: dict) -> str:
    parts = []
    if item.get("page"):
        parts.append(f"Page {item['page']}")
    path = item.get("component_path") or item.get("component")
    if path:
        parts.append(str(path))
    field = item.get("field")
    if field and field not in {"font", "fontfamily", "family", "labelfontfamily", "labelfamily"}:
        parts.append(str(field))
    return " / ".join(parts)
