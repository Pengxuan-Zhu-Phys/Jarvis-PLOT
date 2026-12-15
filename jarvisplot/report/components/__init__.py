"""Concrete report components."""

from .columns import ColumnsComponent
from .divider import DividerComponent
from .figure import FigureComponent
from .table import TableComponent
from .text import (
    CaptionComponent,
    FormulaComponent,
    HeadingComponent,
    LabelComponent,
    ParagraphComponent,
    TextComponent,
)

__all__ = [
    "CaptionComponent",
    "ColumnsComponent",
    "DividerComponent",
    "FigureComponent",
    "FormulaComponent",
    "HeadingComponent",
    "LabelComponent",
    "ParagraphComponent",
    "TableComponent",
    "TextComponent",
]
