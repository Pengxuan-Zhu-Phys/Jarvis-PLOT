"""Resolve the four report font aliases to font files.

The alias names live in ``fonts.json``. Measurement and painting both use
the file chosen here. Only card-declared alternatives may replace a
missing primary file. Glyph fallbacks are handled separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .diagnostics import Diagnostic, ReportFailure
from .jsonio import read_json
from .resources import fixture_root

FONT_SCHEMA = "jarvisplot.report-fonts/draft-1"
FONT_SCHEMA_V2 = "jarvisplot.report-fonts/2"


@dataclass(frozen=True)
class Face:
    alias: str
    path: str
    registered: str


@dataclass
class _FaceMetrics:
    """Mutable cache. The book itself stays a value object."""

    fonts: dict
    glyph_metrics: dict
    win_ascent: dict


@dataclass(frozen=True)
class FontBook:
    faces: tuple[Face, ...]
    fallbacks: tuple[Face, ...] = ()
    _metrics: _FaceMetrics = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._metrics is None:
            object.__setattr__(self, "_metrics", _FaceMetrics({}, {}, {}))

    def face(self, alias: str) -> Face:
        for item in self.faces:
            if item.alias == alias:
                return item
        raise ReportFailure((Diagnostic(
            "REPORT_FONT_MISSING",
            f"Font alias {alias!r} is not in the font card.",
            actual=alias,
            expected=sorted(item.alias for item in self.faces),
        ),))

    def _by_registered(self, registered: str | None, alias: str) -> Face:
        if registered:
            for item in (*self.faces, *self.fallbacks):
                if item.registered == registered:
                    return item
        return self.face(alias)

    def width(self, text: str, alias: str, size: float, registered: str | None = None) -> float:
        from reportlab.pdfbase import pdfmetrics

        name = registered or self.face(alias).registered
        return pdfmetrics.stringWidth(text, name, size)

    def ascent(self, alias: str, size: float) -> float:
        return self.ascent_of(alias, size, registered=None)

    def ascent_of(self, alias: str, size: float, registered: str | None = None) -> float:
        from reportlab.pdfbase import pdfmetrics

        return pdfmetrics.getAscent(self._by_registered(registered, alias).registered, size)

    def descent(self, alias: str, size: float) -> float:
        from reportlab.pdfbase import pdfmetrics

        return pdfmetrics.getDescent(self.face(alias).registered, size)

    def runs(self, text: str, alias: str) -> tuple[tuple[str, str], ...]:
        """Split ``text`` into ``(fragment, registered name)`` runs.

        The primary face is used wherever it covers the code point. An
        explicit fallback from the font card covers the rest. A code point
        with neither face raises ``REPORT_GLYPH_MISSING``.
        """
        primary = self.face(alias)
        fallback = next((item for item in self.fallbacks if item.alias == alias), None)
        parts: list[tuple[str, str]] = []
        missing: list[str] = []
        buffer = ""
        current = ""
        for char in text:
            chosen = self._covered_face(char, primary, fallback)
            if chosen is None:
                missing.append(f"U+{ord(char):04X}")
                continue
            if current and chosen.registered != current:
                parts.append((buffer, current))
                buffer = ""
            current = chosen.registered
            buffer += char
        if missing:
            face = primary
            raise ReportFailure((Diagnostic(
                "REPORT_GLYPH_MISSING",
                f"{alias} cannot draw {', '.join(missing)} with {Path(face.path).name}.",
                source=face.path,
                pointer=f"/faces/{alias}",
                expected=missing,
                actual={"codepoints": missing, "face": face.path, "alias": alias},
            ),))
        if buffer:
            parts.append((buffer, current))
        if not parts and text:
            parts.append((text, primary.registered))
        return tuple(parts)

    def outline(self, alias: str, size: float, text: str, registered: str | None = None):
        """Return ``(xmin, ymin, xmax, ymax)`` in pt, y up from the baseline.

        ``None`` means the run has no outline (spaces). ``"missing"`` means
        a code point has no glyph. The caller treats that as unknown ink.
        """
        face = self._by_registered(registered, alias)
        cmap, font, glyph_set = self._tables(face)
        if any(ord(char) not in cmap for char in text):
            return "missing"
        scale = size / font["head"].unitsPerEm
        from fontTools.pens.boundsPen import BoundsPen

        x = 0.0
        xmin = ymin = float("inf")
        xmax = ymax = float("-inf")
        any_outline = False
        for char in text:
            name = cmap[ord(char)]
            if name == ".notdef":
                return "missing"
            # Cache raw design units within this font book. The caller's
            # size, text order, alias fallback and pen position still apply.
            key = (face.path, name)
            metrics = self._metrics.glyph_metrics
            if key not in metrics:
                glyph = glyph_set[name]
                pen = BoundsPen(glyph_set)
                glyph.draw(pen)
                if len(metrics) >= 4096:
                    metrics.clear()
                metrics[key] = (glyph.width, pen.bounds)
            width, bounds = metrics[key]
            advance = width * scale
            if bounds:
                x0, y0, x1, y1 = bounds
                xmin = min(xmin, x + x0 * scale)
                xmax = max(xmax, x + x1 * scale)
                ymin = min(ymin, y0 * scale)
                ymax = max(ymax, y1 * scale)
                any_outline = True
            x += advance
        if not any_outline:
            return None
        return (xmin, ymin, xmax, ymax)

    def side_bearing(self, alias: str, size: float, text: str, registered: str | None = None) -> float:
        """How far the outline extends left of the pen. Never negative."""
        outline = self.outline(alias, size, text, registered=registered)
        if not isinstance(outline, tuple):
            return 0.0
        return max(0.0, -outline[0])

    def ascent_slack(self, alias: str, size: float, registered: str | None = None) -> float:
        """Win ascent above the baseline ascent, in pt.

        Arial's O sits one design unit above the OS/2 typo ascender and
        inside the win ascent. That overshoot is a face metric. It is not
        a comparison tolerance.
        """
        face = self._by_registered(registered, alias)
        _cmap, font, _glyphs = self._tables(face)
        cached = self._metrics.win_ascent.get(face.path)
        if cached is None:
            table = font["OS/2"]
            cached = int(getattr(table, "usWinAscent", font["hhea"].ascent))
            self._metrics.win_ascent[face.path] = cached
        scale = size / font["head"].unitsPerEm
        return max(0.0, cached * scale - self.ascent_of(alias, size, registered=registered))

    def identity(self) -> tuple[tuple[str, str], ...]:
        return tuple((item.alias, item.path) for item in (*self.faces, *self.fallbacks))

    def _covered_face(self, char: str, primary: Face, fallback: Face | None) -> Face | None:
        if self._has_glyph(primary, char):
            return primary
        if fallback is not None and self._has_glyph(fallback, char):
            return fallback
        return None

    def _has_glyph(self, face: Face, char: str) -> bool:
        cmap, _font, _glyphs = self._tables(face)
        name = cmap.get(ord(char))
        return name is not None and name != ".notdef"

    def _tables(self, face: Face):
        cached = self._metrics.fonts.get(face.path)
        if cached is None:
            from fontTools.ttLib import TTFont

            font = TTFont(face.path)
            cmap = font.getBestCmap() or {}
            cached = (cmap, font, font.getGlyphSet())
            self._metrics.fonts[face.path] = cached
        return cached


from .font_prepare import find_font_file, prepare_font_card, search_directories

_find = find_font_file


def _register_face(alias: str, found: Path, pointer: str, bucket: list[Face], prefix: str,
                   source: Path) -> Diagnostic | None:
    from jarvisplot.fontsys.adapters import report_embedding
    from jarvisplot.fontsys.faces import content_id
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    status = report_embedding(found)
    if not status["compatible"]:
        return Diagnostic(
            "REPORT_FONT_INCOMPATIBLE",
            status["reason"] or f"{found.name} cannot be embedded in a report PDF.",
            source=str(source),
            pointer=pointer,
            actual=str(found),
        )
    digest = content_id(found)[:12]
    registered = f"{prefix}{alias}{digest}"
    if registered not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(registered, str(found)))
    bucket.append(Face(alias, str(found), registered))
    return None


def load_font_book(search: tuple[Path, ...] | None = None, card: Path | None = None) -> FontBook:
    """Register each face selected by the shared font-card preparation."""
    path = card or (fixture_root() / "fonts.json")
    prepared = prepare_font_card(path, search=search)
    if prepared.diagnostics:
        raise ReportFailure(prepared.diagnostics)
    resolved: list[Face] = []
    extra: list[Face] = []
    missing: list[Diagnostic] = []
    for item in prepared.faces:
        failure = _register_face(item.alias, Path(item.path), item.pointer, resolved, "JP", path)
        if failure is not None:
            missing.append(failure)
    for item in prepared.fallbacks:
        failure = _register_face(item.alias, Path(item.path), item.pointer, extra, "JF", path)
        if failure is not None:
            missing.append(failure)
    if missing:
        raise ReportFailure(tuple(missing))
    return FontBook(tuple(resolved), tuple(extra))
