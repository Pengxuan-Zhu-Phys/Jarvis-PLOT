"""Wrap text once and record the line boxes used by both passes."""

from __future__ import annotations

from .boxes import Box, text_region_escape, _text_bounds
from .contracts import LocalContent, Region, TextStyle
from .diagnostics import Diagnostic, ReportFailure
from .ops import TextOp


def text_runs(fonts, text, font, size, color, x, y, *, role="mark", align=0):
    """Resolve once and keep both the actual face and advances for painting."""
    runs = fonts.runs(text, font)
    primary = fonts.face(font).registered
    parts = [(part, name, fonts.width(part, font, size, registered=name)) for part, name in runs]
    width = sum(advance for _, _, advance in parts)
    cursor = x - width * align
    ops = []
    for part, name, advance in parts:
        ops.append(TextOp(cursor, y, part, font, size, color, role=role,
                          registered=None if name == primary else name))
        cursor += advance
    return tuple(ops), width


def layout_text(text: str, style: TextStyle, ctx, *, role: str) -> LocalContent:
    dx, dy = style.offset
    usable = ctx.width - style.right_inset - dx
    if dy >= style.line_height:
        raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Text offset exceeds the line height.",
                                        card_pointer="/style/offset", expected=style.line_height, actual=dy, unit="pt"),))
    if usable <= 0:
        raise ReportFailure((Diagnostic(
            "REPORT_TEXT_OVERFLOW",
            f"The {role} inset leaves no usable width.",
            report_id=ctx.report_id,
            expected=style.right_inset + dx,
            actual=ctx.width,
            unit="pt",
        ),))
    cache = getattr(ctx, "cache", None)
    face = ctx.fonts.face(style.font).path
    key = ("text", text, style.font, face, ctx.fonts.identity(), style.size, style.line_height, style.color, style.offset, usable, role)
    if cache is not None and key in cache:
        return cache[key]

    def fits(line: str) -> bool:
        return _run_width(ctx.fonts, line, style.font, style.size) <= usable

    # Reject a missing code point before wrapping, so the diagnostic names the glyph.
    ctx.fonts.runs(text, style.font)
    lines = _wrap(text, fits)
    operations = []
    regions = []
    for index, line in enumerate(lines):
        top = index * style.line_height
        drawn, _ = text_runs(ctx.fonts, line, style.font, style.size, style.color, dx, top + dy, role=role)
        operations.extend(drawn)
        regions.append(Region(0.0, top, usable + dx, style.line_height, role, pointer=f"/{role}/lines/{index}"))
    _require_lines(ctx.fonts, operations, regions, style.font)
    local = LocalContent(
        style.line_height * len(lines),
        tuple(operations),
        lines=tuple(lines),
        regions=tuple(regions),
    )
    if cache is not None:
        cache[key] = local
    return local


def _run_width(fonts, text: str, alias: str, size: float) -> float:
    return sum(fonts.width(fragment, alias, size, registered=registered) for fragment, registered in fonts.runs(text, alias))


def _require_lines(fonts, operations: list[TextOp], regions: list[Region], alias: str) -> None:
    diagnostics = []
    for operation in operations:
        region = next(item for item in regions if item.y <= operation.y < item.y + item.h)
        ink = _text_bounds(operation, fonts)
        if ink == "unknown" or ink is None:
            continue
        slack_above = fonts.ascent_slack(alias, operation.size, registered=operation.registered)
        slack_left = fonts.side_bearing(alias, operation.size, operation.text, registered=operation.registered)
        side = text_region_escape(ink, Box(region.x, region.y, region.w, region.h), slack_above=slack_above, slack_left=slack_left)
        if side is None:
            continue
        diagnostics.append(Diagnostic(
            "REPORT_INK_OVERFLOW",
            f"The {region.role} glyphs extend past the {side} of the line.",
            role=region.role,
            pointer=region.pointer,
            expected={"x": region.x, "y": region.y, "w": region.w, "h": region.h},
            actual={"x": ink.x, "y": ink.y, "w": ink.w, "h": ink.h, "side": side},
            unit="pt",
        ))
    if diagnostics:
        raise ReportFailure(tuple(diagnostics))


def _wrap(text: str, fits) -> list[str]:
    lines: list[str] = []
    paragraphs = text.splitlines()
    if not paragraphs:
        raise ReportFailure((Diagnostic("REPORT_TEXT_EMPTY", "Text is empty."),))
    for paragraph in paragraphs:
        line = ""
        words = paragraph.split()
        if not words:
            continue
        for word in words:
            if not fits(word):
                raise ReportFailure((Diagnostic(
                    "REPORT_TEXT_OVERFLOW",
                    f"The word {word!r} is wider than the column.",
                    actual=word,
                ),))
            attempt = (line + " " + word).strip()
            if fits(attempt):
                line = attempt
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    if not lines:
        raise ReportFailure((Diagnostic("REPORT_TEXT_EMPTY", "Text is empty."),))
    return lines
