"""Text components share one measurement path and keep distinct roles."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from ..contracts import TextContent, TextStyle
from ..textflow import layout_text
from .base import AbstractComponent


@dataclass(frozen=True)
class TextComponent(AbstractComponent[TextContent, TextStyle]):
    def _measure(self, ctx):
        return layout_text(self.content.text, self.card.style, ctx, role=self.role)

    @property
    @abstractmethod
    def role(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class HeadingComponent(TextComponent):
    @property
    def role(self) -> str:
        return "heading"


@dataclass(frozen=True)
class LabelComponent(TextComponent):
    @property
    def role(self) -> str:
        return "label"


@dataclass(frozen=True)
class ParagraphComponent(TextComponent):
    @property
    def role(self) -> str:
        return "paragraph"


@dataclass(frozen=True)
class CaptionComponent(TextComponent):
    @property
    def role(self) -> str:
        return "caption"


@dataclass(frozen=True)
class FormulaComponent(TextComponent):
    @property
    def role(self) -> str:
        return "formula"
