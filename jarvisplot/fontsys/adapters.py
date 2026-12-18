"""Renderer adapters. Adding a renderer means registering one adapter."""
from __future__ import annotations

import threading
from pathlib import Path

_ADAPTERS: dict[str, "FontAdapter"] = {}
_COMPAT: dict[tuple, dict] = {}
_LOCK = threading.RLock()
_BUILTINS_READY = False
_BUILTIN_ORDER = ("figure", "report", "flowchart")


class AdapterRegistrationError(ValueError):
    """A renderer name is already owned and cannot be replaced silently."""


class FontAdapter:
    """Compatibility for one renderer. Discovery in another renderer is not proof."""

    name = ""

    def compatibility(self, resolved: dict) -> dict:
        raise NotImplementedError

    def register(self, resolved: dict) -> str | None:
        """Register the resolved file when this renderer needs a global name.

        The default does nothing and writes nothing. Report registration lives
        with the report font book so a probe cannot leak into a PDF.
        """
        del resolved
        return None


class MatplotlibFontAdapter(FontAdapter):
    name = "figure"

    def compatibility(self, resolved: dict) -> dict:
        path = Path(resolved.get("file") or resolved.get("path") or "")
        if not path.is_file():
            return {"compatible": False, "reason": "No font file was selected for Matplotlib."}
        try:
            from matplotlib.ft2font import FT2Font

            FT2Font(str(path))
        except Exception as exc:
            return {"compatible": False, "reason": f"Matplotlib cannot read {path.name}: {exc}"}
        return {"compatible": True, "reason": None}


class ReportFontAdapter(FontAdapter):
    """The same ReportLab load the report renderer uses, without registering it."""

    name = "report"

    def compatibility(self, resolved: dict) -> dict:
        path = Path(resolved.get("file") or "")
        if not path.is_file():
            return {"compatible": False, "reason": "No standalone font file is available for PDF embedding."}
        if path.suffix.lower() not in {".ttf", ".otf"}:
            return {
                "compatible": False,
                "reason": (
                    f"{path.name} is not a standalone TrueType or OpenType file. "
                    "A Matplotlib match is not PDF compatibility."
                ),
            }
        return report_embedding(path)


class FlowchartFontAdapter(MatplotlibFontAdapter):
    name = "flowchart"


def _builtin_adapters() -> tuple[FontAdapter, ...]:
    return (MatplotlibFontAdapter(), ReportFontAdapter(), FlowchartFontAdapter())


def _ensure_builtins_locked() -> None:
    """Install figure, report and flowchart once. Custom adapters cannot block this."""
    global _BUILTINS_READY
    if _BUILTINS_READY:
        return
    for adapter in _builtin_adapters():
        _ADAPTERS.setdefault(adapter.name, adapter)
    _BUILTINS_READY = True


def _drop_resolution_cache() -> None:
    try:
        from .resolver import clear_resolution_cache

        clear_resolution_cache()
    except Exception:
        pass


def register_adapter(adapter: FontAdapter) -> None:
    """Register a renderer. Built-in names stay built-in. A second type under one name fails.

    The same adapter class may be registered again. That refreshes the instance
    and drops cached compatibility. A different class for an existing name raises
    :class:`AdapterRegistrationError`.
    """
    if not adapter.name:
        raise AdapterRegistrationError("A font renderer adapter needs a name.")
    with _LOCK:
        _ensure_builtins_locked()
        current = _ADAPTERS.get(adapter.name)
        if current is not None and type(current) is not type(adapter):
            raise AdapterRegistrationError(
                f"Renderer {adapter.name!r} is already registered as {type(current).__name__}. "
                "Choose a new renderer name, or register the same adapter class again."
            )
        _ADAPTERS[adapter.name] = adapter
        _COMPAT.clear()
    _drop_resolution_cache()


def adapters() -> tuple[FontAdapter, ...]:
    """Built-ins first, in a fixed order, then custom renderers by name."""
    with _LOCK:
        _ensure_builtins_locked()
        names = [name for name in _BUILTIN_ORDER if name in _ADAPTERS]
        names.extend(sorted(name for name in _ADAPTERS if name not in _BUILTIN_ORDER))
        return tuple(_ADAPTERS[name] for name in names)


def clear_compatibility_cache() -> None:
    with _LOCK:
        _COMPAT.clear()


def _probe(adapter: FontAdapter, resolved: dict) -> dict:
    from .stats import record

    path = str(resolved.get("file") or resolved.get("path") or "")
    key = (adapter.name, path, resolved.get("sha256"), resolved.get("collection_index"))
    cached = _COMPAT.get(key)
    if cached is not None:
        record("cache_hits")
        return cached
    record("cache_misses")
    record("compatibility_probe_count")
    try:
        result = adapter.compatibility(resolved)
    except Exception as exc:
        result = {"compatible": False, "reason": f"{adapter.name} could not probe the font: {exc}"}
    if path and len(_COMPAT) < 512:
        _COMPAT[key] = result
    elif path and len(_COMPAT) >= 512:
        _COMPAT.clear()
        _COMPAT[key] = result
    return result


def compatibility_for(name: str, resolved: dict) -> dict:
    """Probe one renderer. An unregistered required renderer does not pass."""
    with _LOCK:
        _ensure_builtins_locked()
        adapter = _ADAPTERS.get(name)
        if adapter is None:
            return {
                "compatible": False,
                "missing_adapter": True,
                "reason": f"Required renderer {name!r} has no registered adapter.",
            }
        return _probe(adapter, resolved)


def renderer_compatibility(resolved: dict) -> dict:
    with _LOCK:
        _ensure_builtins_locked()
        names = [name for name in _BUILTIN_ORDER if name in _ADAPTERS]
        names.extend(sorted(name for name in _ADAPTERS if name not in _BUILTIN_ORDER))
        return {name: _probe(_ADAPTERS[name], resolved) for name in names}


def report_embedding(path: Path) -> dict:
    """Open a font the way ReportLab embeds it. Do not register it or write a file.

    Glyph metrics used by report layout (advance widths, ascent, descent) are
    required. PostScript/CFF outlines raise ReportLab's TTFError and are reported
    as incompatible instead of escaping as an uncaught exception.
    """
    path = Path(path)
    try:
        from reportlab.pdfbase.ttfonts import TTFont, TTFError
    except Exception as exc:
        return {"compatible": False, "reason": f"ReportLab is unavailable: {exc}"}
    try:
        font = TTFont(f"JarvisProbe{path.name}", str(path))
    except TTFError as exc:
        return {
            "compatible": False,
            "reason": f"ReportLab cannot embed {path.name}: {exc}",
            "error": type(exc).__name__,
        }
    except Exception as exc:
        return {
            "compatible": False,
            "reason": f"ReportLab cannot embed {path.name}: {exc}",
            "error": type(exc).__name__,
        }
    face = getattr(font, "face", None)
    if face is None:
        return {"compatible": False, "reason": f"{path.name} did not produce ReportLab glyph metrics."}
    widths = getattr(face, "charWidths", None)
    ascent = getattr(face, "ascent", None)
    descent = getattr(face, "descent", None)
    if not widths or ascent is None or descent is None:
        return {
            "compatible": False,
            "reason": f"{path.name} is missing the glyph advances or vertical metrics report layout requires.",
        }
    return {"compatible": True, "reason": None}
