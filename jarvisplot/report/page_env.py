"""Shared records for page components.

Flow measurement and page composition stay on separate objects. A page
component reads this environment and returns drawing operations. It does
not change the body plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any


from .contracts import PageOccurrence
from .geometry import Frame
from .diagnostics import Diagnostic, ReportFailure
from .ops import TextOp


@dataclass(frozen=True)
class PageEnv:
    frame: Frame
    fonts: Any
    values: dict[str, Any]
    content_h: float
    cap: float
    sheet: int
    full_frame: bool = False


@dataclass(frozen=True)
class PageDraw:
    operations: tuple[Any, ...] = ()
    boxes: tuple[tuple[str, float, float, float, float], ...] = ()
    occurrences: tuple[PageOccurrence, ...] = ()


@dataclass(frozen=True)
class LeafContent:
    visible: bool
    text: str | None = None
    field: str | None = None
    label: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class PlacedChild:
    component: Any
    column: int
    dx: float
    dy: float
    visible: bool


@dataclass(frozen=True)
class BandContent:
    visible: bool
    children: tuple[PlacedChild, ...]


def bind(template: str, values: dict[str, Any], *, cid: str | None = None, source: str | None = None) -> str:
    """Substitute ``{name}`` placeholders. Unknown names and stray braces fail."""
    if not isinstance(template, str):
        raise ReportFailure((Diagnostic(
            "REPORT_PAGE_BINDING",
            "A page binding must be a string.",
            cid=cid,
            source=source,
            actual=template,
        ),))
    stripped = re.sub(r"\{[a-z_]+\}", "", template)
    if re.search(r"[{}]", stripped):
        raise ReportFailure((Diagnostic(
            "REPORT_PAGE_BINDING",
            f"Invalid page template {template!r}.",
            cid=cid,
            source=source,
            actual=template,
        ),))

    def substitute(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BINDING",
                f"Unknown page binding {key!r}.",
                cid=cid,
                source=source,
                actual=key,
            ),))
        return _plain(values[key])

    return re.sub(r"\{([a-z_]+)\}", substitute, template)


def _plain(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def place_text(env: PageEnv, x: float, y: float, value: str, font: str, size: float, color: str, offset: tuple[float, float], *, cid: str) -> tuple[tuple[TextOp, ...], tuple[float, float, float, float]]:
    """Place resolved text runs and reject text that leaves the page.

    Missing glyphs use the same font service as body text. The returned
    runs are the runs measurement and painting both keep.
    """
    dx, dy = offset
    x += dx
    y += dy
    if color == "lane":
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"{cid} uses the lane color without a lane.",
            cid=cid,
            actual=color,
        ),))
    try:
        from .textflow import text_runs
        operations, width = text_runs(env.fonts, value, font, size, color, x, y)
    except ReportFailure as exc:
        raise ReportFailure(tuple(replace(
            item,
            cid=item.cid or cid,
            message=f"{cid} {item.message}",
        ) for item in exc.diagnostics)) from exc
    height = size
    frame = env.frame
    if (
        x < -frame.margin_x
        or x + width > frame.content_w + frame.margin_x
        or y < -frame.margin_y
        or y + height > env.content_h + frame.margin_y
    ):
        raise ReportFailure((Diagnostic(
            "REPORT_PAGE_BOUNDS",
            f"{cid} text falls outside the page.",
            cid=cid,
            actual=value,
            unit="pt",
        ),))
    return operations, (x, y, width, height)


def address(sheet: int, cid: str, *parts: object) -> str:
    tail = "".join(f" / {part}" for part in parts)
    return f"sheet {sheet} / {cid}{tail}"
