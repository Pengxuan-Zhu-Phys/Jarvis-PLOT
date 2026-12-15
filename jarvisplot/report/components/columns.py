"""Column groups delegate measurement to the shared flow service."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import ColumnContent, ColumnStyle
from .base import AbstractComponent


@dataclass(frozen=True)
class ColumnsComponent(AbstractComponent[ColumnContent, ColumnStyle]):
    def _measure(self, ctx):
        return ctx.services.columns(self, ctx)
