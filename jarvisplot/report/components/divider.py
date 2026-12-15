"""A divider centers its stroke in the declared content height."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import DividerContent, DividerStyle, LocalContent
from ..ops import LineOp
from .base import AbstractComponent


@dataclass(frozen=True)
class DividerComponent(AbstractComponent[DividerContent, DividerStyle]):
    def _measure(self, ctx) -> LocalContent:
        style = self.card.style
        # The stroke sits halfway down the declared content height. When that
        # height is already a multiple of the cell, it is also the block center.
        y = style.height / 2
        return LocalContent(style.height, (LineOp(0.0, y, ctx.width, y, style.color, style.stroke),))
