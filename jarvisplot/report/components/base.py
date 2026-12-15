"""Abstract component contract.

``measure`` is final. Subclasses return local geometry from ``_measure``.
A component does not own a canvas, an output path, or a design-mode flag.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Generic, TypeVar, final

from ..contracts import BlockIdentity, LocalContent, ResolvedCard, StyleT
from ..diagnostics import ReportFailure

ContentT = TypeVar("ContentT")


@dataclass(frozen=True)
class AbstractComponent(ABC, Generic[ContentT, StyleT]):
    identity: BlockIdentity
    content: ContentT
    card: ResolvedCard

    @final
    def measure(self, ctx):
        try:
            local = self._measure(ctx)
        except ReportFailure as exc:
            raise ReportFailure(tuple(_stamp(item, self) for item in exc.diagnostics)) from exc
        if not isinstance(local, LocalContent):
            raise TypeError(f"{type(self).__name__} returned {type(local).__name__}")
        return ctx.placement.allocate(self.identity, self.card.ref, ctx.width, local)

    @abstractmethod
    def _measure(self, ctx) -> LocalContent:
        """Return the natural height and local drawing operations."""
        raise NotImplementedError


def _stamp(diagnostic, component: AbstractComponent):
    return replace(
        diagnostic,
        report_id=diagnostic.report_id or component.identity.report_id,
        cid=diagnostic.cid or component.identity.cid,
        format_id=diagnostic.format_id or component.card.ref.format_id,
        pointer=diagnostic.pointer or component.identity.pointer,
        source=diagnostic.source or component.card.ref.origin,
    )
