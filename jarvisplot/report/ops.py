"""Backend-neutral drawing operations.

Components emit these records. The PDF adapter is the only module that
turns them into a page description. ``role`` names the mark for validation.
A viewport clip may hide a data series. It must not hide a label.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextOp:
    x: float
    y: float
    text: str
    font: str
    size: float
    color: str
    role: str = "mark"
    registered: str | None = None
    card_pointer: str | None = None
    vertical: bool = False  # Rotate 90 degrees counterclockwise around (x, y).


@dataclass(frozen=True)
class LineOp:
    x0: float
    y0: float
    x1: float
    y1: float
    color: str
    stroke: float
    dash: tuple[float, ...] | None = None
    role: str = "mark"
    card_pointer: str | None = None


@dataclass(frozen=True)
class RectOp:
    x: float
    y: float
    w: float
    h: float
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 0.0
    dash: tuple[float, ...] | None = None
    role: str = "mark"


@dataclass(frozen=True)
class PathOp:
    points: tuple[tuple[float, float], ...]
    color: str
    stroke: float
    fill: str | None = None
    close: bool = False
    dash: tuple[float, ...] | None = None
    role: str = "mark"


@dataclass(frozen=True)
class CircleOp:
    cx: float
    cy: float
    radius: float
    fill: str | None
    stroke: str | None
    stroke_width: float = 0.0
    role: str = "mark"


@dataclass(frozen=True)
class PDFOp:
    content: bytes
    x: float
    y: float
    w: float
    h: float
    role: str = "vector_figure"


@dataclass(frozen=True)
class ImageOp:
    path: str
    x: float
    y: float
    w: float
    h: float
    role: str = "mark"


@dataclass(frozen=True)
class ClipOp:
    x: float
    y: float
    w: float
    h: float
    operations: tuple[object, ...]
    role: str = "clip"


@dataclass(frozen=True)
class AlphaOp:
    alpha: float
    operations: tuple[object, ...]
    role: str = "mark"


Operation = PDFOp | TextOp | LineOp | RectOp | PathOp | CircleOp | ImageOp | ClipOp | AlphaOp

# Data marks may cross a declared viewport. Everything else must fit its region.
DATA_ROLES = frozenset({"series", "data"})
# A viewport clip limits the visible union. It is not evidence that a child fits.
VIEWPORT_ROLE = "viewport"
