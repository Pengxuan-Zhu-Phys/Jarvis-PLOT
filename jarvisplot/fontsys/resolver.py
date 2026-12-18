"""One resolution policy for every renderer.

Explicit filenames and explicit family names win. Declared substitution
chains apply only to the recommended family that owns the chain.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .card import FontCardUsageError, _family_name, _validate_value, load_font_card
from .faces import _EXTRACT_SETTINGS, collection_index, content_id, extract_face, file_identity, glyphs_missing
from .model import FontRequest, ResolvedFont
from .policy import alias_names, fallbacks_for, math_family, normalize_style, substitution, weight_value
from .registry import classify_source, match_managed, register_managed

_FONT_SUFFIXES = frozenset({".ttf", ".otf", ".ttc", ".otc"})


def alias_of(value: str) -> str | None:
    text = str(value).strip()
    names = alias_names()
    if text.startswith("@"):
        name = text[1:]
        if name not in names:
            choices = ", ".join(f"@{item}" for item in names)
            raise FontCardUsageError(f"Unknown font alias {value!r}. Choose {choices}.")
        return name
    if text in names:
        return text
    return None


def _configured_family(alias: str, seen: set[str] | None = None) -> str:
    seen = set() if seen is None else seen
    if alias in seen:
        raise FontCardUsageError(f"Font alias @{alias} refers to itself. Set it to a font family name.")
    seen.add(alias)
    card = load_font_card()
    if alias == "math":
        value = math_family(card["math"]["fontset"])
    else:
        value = card["families"][alias]
    nested = alias_of(value)
    if nested:
        return _configured_family(nested, seen)
    return _family_name(value)


def _filename(family: str) -> bool:
    return Path(family).suffix.lower() in _FONT_SUFFIXES


def _search_filename(family: str) -> Path | None:
    direct = Path(family).expanduser()
    if direct.is_file():
        return direct.resolve()
    name = Path(family).name
    if name != family and ("/" in family or "\\" in family):
        return None
    from .registry import read_registry, stored_path

    for record in read_registry()["faces"]:
        names = {record.get("filename")} | set(record.get("original_filenames") or [])
        if name in names:
            path = stored_path(record)
            if path.is_file():
                return path.resolve()
    from matplotlib import font_manager

    for font in font_manager.fontManager.ttflist:
        if Path(font.fname).name == name and Path(font.fname).is_file():
            return Path(font.fname).resolve()
    return None


def _actual_family(path: str, family: str):
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    face = FT2Font(path)
    actual = next((font.name for font in font_manager.fontManager.ttflist
                   if font.fname == path and font.name.casefold() == family.casefold()), face.family_name)
    return actual, face.style_name


_MATCH_LOCAL: ContextVar[dict | None] = ContextVar("jarvisplot_match_local", default=None)


@contextmanager
def match_scope():
    """Reuse identical font lookups inside one style pass.

    One style pass takes one snapshot per request. A later render starts fresh.
    """
    token = _MATCH_LOCAL.set({})
    try:
        yield
    finally:
        _MATCH_LOCAL.reset(token)


def match_font(family: str, weight="normal", style: str = "normal") -> dict:
    """Choose an installed file without extracting TTC faces (no recursion)."""
    local = _MATCH_LOCAL.get()
    key = (str(family), str(weight), str(style))
    if local is not None and key in local:
        return dict(local[key])
    result = _match_font_uncached(family, weight, style)
    if local is not None:
        local[key] = dict(result)
    return result


def _match_font_uncached(family: str, weight="normal", style: str = "normal") -> dict:
    """Choose an installed file without extracting TTC faces (no recursion)."""
    _validate_value("roles.text.weight", weight)
    _validate_value("roles.text.style", style)
    alias = None
    requested_token = family
    if _filename(family):
        _validate_value("roles.text.family", Path(family).stem or family)
        register_managed()
        found = _search_filename(family)
        if found is None:
            raise ValueError(
                f"Font file {family!r} is unavailable. An explicit filename is never substituted. "
                "Install that file with `jplot fonts install`, or set a family name instead."
            )
        actual, style_name = _actual_family(str(found), Path(found).stem)
        return {
            "requested_family": requested_token,
            "family": actual,
            "weight": weight,
            "style": style,
            "path": str(found),
            "fallback": False,
            "fallback_reason": None,
            "fallback_candidates": [requested_token],
            "alias": None,
            "face": style_name,
            "source": classify_source(found),
        }
    _validate_value("roles.text.family", family[1:] if str(family).startswith("@") else family)
    alias = alias_of(family)
    if alias:
        family = _configured_family(alias)
    family = _family_name(family)
    requested = family
    candidates = fallbacks_for(requested)
    register_managed()
    from matplotlib import font_manager

    path = None
    selected = requested
    source = None
    recorded_index = None
    for candidate in candidates:
        managed = match_managed(candidate, weight, style)
        if managed is not None:
            path = managed["path"]
            selected = candidate
            source = "managed"
            recorded_index = managed.get("collection_index")
            break
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=[candidate], weight=weight, style=style),
                fallback_to_default=False,
            )
            selected = candidate
            source = classify_source(Path(path))
            break
        except ValueError:
            continue
    if path is None:
        chain = ""
        if len(candidates) > 1:
            chain = " Tried " + " → ".join(candidates) + "."
        raise ValueError(
            f"Font {requested!r} is unavailable; install it or use "
            f"`jplot fonts list` and explicitly set an installed family.{chain}"
        )
    actual, style_name = _actual_family(path, selected)
    fallback = selected.casefold() != requested.casefold() and len(candidates) > 1
    return {
        "requested_family": requested,
        "family": actual,
        "weight": weight,
        "style": style,
        "path": str(Path(path).resolve()),
        "fallback": fallback,
        "fallback_reason": f"{requested} is unavailable; selected installed {actual}" if fallback else None,
        "fallback_candidates": list(candidates),
        "alias": alias,
        "face": style_name,
        "source": source,
        "collection_index": recorded_index,
    }


def _selected_record(source: Path, index: int) -> dict | None:
    from .faces import describe_file

    try:
        records = describe_file(source)
    except ValueError:
        return None
    return next((item for item in records if item["collection_index"] == index), records[0] if records else None)


def locate_face(family: str, weight="normal", style: str = "normal") -> tuple[dict, int | None, str | None]:
    """Resolve a request to one source file and the face extracted from that file.

    A managed collection contributes only a registered index. Removing one
    face does not leave the other indexes available through a second search.
    """
    result = match_font(family, weight, style)
    source = Path(result["path"])
    suffix = source.suffix.lower()
    recorded = result.get("collection_index")
    if suffix in {".ttc", ".otc"}:
        from .registry import index_is_registered, is_managed, registered_collection_index

        if recorded is not None and index_is_registered(source, int(recorded)):
            index = int(recorded)
        elif is_managed(source):
            exact = registered_collection_index(source, weight, style)
            if exact is None:
                result = {
                    **result,
                    "rejected_index": True,
                    "fallback_reason": (
                        f"No registered face in {source.name} matches weight {weight} and style {style}. "
                        "A removed collection face is not selected again."
                    ),
                }
                return result, None, None
            index = exact
        else:
            index = int(recorded) if recorded is not None else collection_index(source, result["family"], weight, style)
    else:
        index = 0
    usable = extract_face(source, index)
    return result, index, usable


def _normalized_style(style: str) -> str:
    return normalize_style(style)


def _weight_reason(request, source: Path, index: int, actual_weight, requested_weight,
                   requested_style: str, variable: bool) -> str:
    """Name the face that was found and the weights that face's file actually has."""
    reason = (
        f"requested weight {request.weight} ({requested_weight}) but "
        f"{source.name} face {index} provides {actual_weight}"
    )
    if variable:
        reason += "; the variable font was not instantiated at the requested weight"
    from .faces import describe_file

    try:
        records = describe_file(source)
    except ValueError:
        records = []
    same_style = []
    bold_name = None
    for item in records:
        style = _normalized_style(item.get("style") or "normal")
        if style != requested_style:
            continue
        try:
            weight = int(item.get("weight"))
        except (TypeError, ValueError):
            continue
        same_style.append(weight)
        if (
            weight == 700
            and requested_weight == 600
            and requested_style in {"italic", "oblique"}
            and bold_name is None
        ):
            bold_name = item.get("style_name") or "Bold Oblique"
    available = sorted(set(same_style))
    if available:
        shown = ", ".join(str(item) for item in available)
        reason += f"; available {requested_style} weights: {shown}"
    if bold_name is not None:
        reason += f". Use weight 700 for {bold_name}."
    return reason


def _unresolved(request: FontRequest, result: dict) -> ResolvedFont:
    reason = result.get("fallback_reason") or (
        f"Font {request.family!r} has no registered face for weight {request.weight} and style {request.style}."
    )
    return ResolvedFont(
        requested_alias=result.get("alias") or request.alias,
        requested_family=result.get("requested_family") or request.family,
        requested_weight=request.weight,
        requested_style=request.style,
        selected_family=None,
        actual_weight=None,
        actual_style=None,
        original_source=result.get("path"),
        usable_file=None,
        source=result.get("source"),
        sha256=None,
        collection_index=0,
        version=None,
        status="MISSING",
        reason=reason,
        missing_glyphs=(),
        fallback=bool(result.get("fallback")),
        fallback_candidates=tuple(result.get("fallback_candidates") or ()),
        face=None,
        weight_ok=False,
        style_ok=False,
        glyphs_checked=False,
        ok=False,
    )


def resolve_request(request: FontRequest) -> ResolvedFont:
    """Resolve one request. The usable file always comes from the chosen source."""
    result, index, usable = locate_face(request.family, request.weight, request.style)
    if usable is None or index is None:
        return _unresolved(request, result)
    source = Path(result["path"])
    record = _selected_record(source, index)
    from matplotlib.ft2font import FT2Font

    face = FT2Font(usable)
    actual_weight = int(record["weight"]) if record else None
    actual_style = _normalized_style(record["style"]) if record else _normalized_style(face.style_name)
    requested_weight = weight_value(request.weight)
    requested_style = _normalized_style(request.style)
    variable = bool(record and record.get("variable"))
    weight_ok = actual_weight == requested_weight and not (variable and actual_weight != requested_weight)
    style_ok = actual_style == requested_style
    if variable and actual_weight != requested_weight:
        weight_ok = False
    missing = tuple(glyphs_missing(Path(usable), request.text or ""))
    policy = substitution()
    family_fallback = bool(result["fallback"])
    if family_fallback and not policy["declared_family_chain"]:
        status = "MISSING"
    elif not weight_ok or not style_ok:
        if policy["nearest_weight"] and style_ok and actual_weight is not None:
            status = "SUBSTITUTED"
        else:
            status = "MISSING"
    elif family_fallback:
        status = "FALLBACK"
    elif missing:
        status = "MISSING"
    else:
        status = "EXACT"
    reason = result.get("fallback_reason")
    if not weight_ok:
        reason = _weight_reason(
            request, source, index, actual_weight, requested_weight, requested_style, variable,
        )
    elif not style_ok:
        reason = f"requested style {requested_style} but {source.name} face {index} is {actual_style}"
    if missing:
        glyph_reason = f"{Path(usable).name} has no glyph for {', '.join(missing)}"
        reason = f"{reason}; {glyph_reason}" if reason else glyph_reason
    if status == "SUBSTITUTED" and reason and "substituted" not in reason.casefold():
        reason = f"substituted; {reason}"
    ok = status in {"EXACT", "FALLBACK", "SUBSTITUTED"} and not missing
    if request.strict and status != "EXACT":
        ok = False
    version = record.get("version") if record else None
    return ResolvedFont(
        requested_alias=result.get("alias") or request.alias,
        requested_family=result["requested_family"],
        requested_weight=request.weight,
        requested_style=request.style,
        selected_family=face.family_name,
        actual_weight=actual_weight,
        actual_style=actual_style,
        original_source=str(source),
        usable_file=str(Path(usable).resolve()),
        source=result.get("source"),
        sha256=content_id(source),
        collection_index=index,
        version=version,
        status=status,
        reason=reason,
        missing_glyphs=missing,
        fallback=family_fallback,
        fallback_candidates=tuple(result.get("fallback_candidates") or ()),
        face=face.style_name,
        weight_ok=weight_ok,
        style_ok=style_ok,
        glyphs_checked=request.text is not None,
        ok=ok,
    )


_RESOLVE: dict[tuple, tuple[tuple, dict]] = {}
_RESOLVE_EPOCH: tuple | None = None


def clear_resolution_cache() -> None:
    """Drop cached resolutions. Content hashes stay until the file stat changes."""
    global _RESOLVE_EPOCH
    _RESOLVE.clear()
    _RESOLVE_EPOCH = None


def _snapshot_identity(payload: dict) -> tuple | None:
    """Identity of the source and the extracted face. ``None`` means do not reuse it."""
    source = payload.get("original_source") or payload.get("path")
    usable = payload.get("usable_file") or payload.get("file")
    if not source and not usable:
        return None
    source_id = file_identity(Path(source)) if source else None
    usable_id = source_id if usable == source else file_identity(Path(usable)) if usable else None
    if source and source_id is None:
        return None
    if usable and usable_id is None:
        return None
    return (source_id, usable_id, int(payload.get("collection_index") or 0), _EXTRACT_SETTINGS)


def _invalidate_changed_file() -> None:
    # A replaced file can still have the exact same path in FontProperties.
    # Release cached FreeType handles and all derived measurements together.
    from matplotlib import font_manager, text
    from .registry import invalidate_caches

    invalidate_caches(library=False)
    for module, name in ((font_manager, "_get_font"), (text, "_get_text_metrics_with_cache_impl")):
        clear = getattr(getattr(module, name, None), "cache_clear", None)
        if clear is not None:
            clear()


def _probe_renderers(payload: dict, renderers: tuple[str, ...] | None) -> dict:
    if renderers is None:
        from .adapters import renderer_compatibility

        return renderer_compatibility(payload)
    if not renderers:
        return {}
    from .adapters import compatibility_for

    return {name: compatibility_for(name, payload) for name in renderers}


def _remember_resolution(key: tuple, payload: dict, epoch: tuple) -> None:
    global _RESOLVE_EPOCH
    if _RESOLVE_EPOCH != epoch or len(_RESOLVE) >= 512:
        _RESOLVE.clear()
        _RESOLVE_EPOCH = epoch
    identity = _snapshot_identity(payload)
    if identity is not None:
        _RESOLVE[key] = (identity, payload)


def _finish(payload: dict, text: str | None, strict: bool) -> dict:
    """Apply text coverage and strict mode without caching the text."""
    data = dict(payload)
    data["renderers"] = {name: dict(info) for name, info in payload["renderers"].items()}
    data["fallback_candidates"] = list(payload.get("fallback_candidates") or [])
    source = data.get("original_source") or data.get("path")
    index = int(data.get("collection_index") or 0)
    if text is None or not source or not data.get("file"):
        data["glyphs_checked"] = False
        data["glyphs_missing"] = []
        data["missing_glyphs"] = []
    else:
        missing = glyphs_missing(Path(source), text, index)
        data["glyphs_checked"] = True
        data["glyphs_missing"] = missing
        data["missing_glyphs"] = missing
        if missing and data.get("status") == "EXACT":
            data["status"] = "MISSING"
            glyph_reason = f"{Path(data.get('file') or source).name} has no glyph for {', '.join(missing)}"
            reason = data.get("reason")
            data["reason"] = f"{reason}; {glyph_reason}" if reason else glyph_reason
            data["substitution_reason"] = data["reason"]
    from .decision import evaluate_resolution

    decision = evaluate_resolution(data, strict=strict)
    data["status"] = decision.status
    data["substitution_status"] = decision.status
    data["ok"] = decision.accepted
    if decision.reason:
        data["reason"] = decision.reason
        data["substitution_reason"] = decision.reason
    return data


def resolve_font(family: str, weight="normal", style: str = "normal", *, text: str | None = None,
                 strict: bool = False, renderers: tuple[str, ...] | None = None) -> dict:
    """Resolve a family or alias. The dict is the compatible form of ResolvedFont.

    Repeated requests with the same family, weight, style and renderer probe
    reuse one resolution. Text and strict mode are applied afterwards, so the
    cache does not grow with every string.
    """
    from .epoch import font_generation
    from .stats import record

    record("font_resolution_count")
    alias = alias_of(family)
    epoch = font_generation()
    probe = None if renderers is None else tuple(renderers)
    # Resolve explicit paths again when a symlink or the working directory changes.
    direct = Path(family).expanduser().resolve() if _filename(family) else None
    key = (epoch, str(family), str(weight), str(style), probe, direct)
    cached = _RESOLVE.get(key)
    if cached is not None:
        identity, base = cached
        if _snapshot_identity(base) == identity:
            record("cache_hits")
            return _finish(base, text, strict)
        _invalidate_changed_file()
        epoch = font_generation()
        key = (epoch, *key[1:])
    record("cache_misses")
    resolved = resolve_request(FontRequest(
        family=family, weight=weight, style=style, text=None, strict=False, alias=alias,
    ))
    payload = resolved.to_dict()
    payload["renderers"] = _probe_renderers(payload, renderers)
    _remember_resolution(key, payload, epoch)
    return _finish(payload, text, strict)


def _decision(payload: dict, strict: bool) -> bool:
    """Acceptance after renderer diagnostics. A failed status is never accepted."""
    if payload.get("status") == "MISSING" or payload.get("glyphs_missing"):
        return False
    if strict and payload.get("status") != "EXACT":
        return False
    if not strict and payload.get("status") not in {"EXACT", "FALLBACK", "SUBSTITUTED"}:
        return False
    return True
