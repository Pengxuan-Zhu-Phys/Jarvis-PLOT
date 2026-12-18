"""Immutable font requests and the one resolution result every renderer uses."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FontRequest:
    """What a caller asked to resolve.

    ``family`` may be an alias (``@mono``), a family name, or a font filename.
    Location fields are set by document preflight and stay empty for a direct
    resolve.
    """

    family: str
    weight: object = "normal"
    style: str = "normal"
    text: str | None = None
    strict: bool = False
    alias: str | None = None
    document: str | None = None
    page: int | None = None
    component: str | None = None
    component_path: str | None = None
    source_card: str | None = None
    field: str | None = None


@dataclass(frozen=True)
class ResolvedFont:
    """The face a request resolved to, including the file renderers must use.

    ``usable_file`` is the standalone face extracted from the original source.
    Callers must not discard it and search again by family name.
    """

    requested_alias: str | None
    requested_family: str
    requested_weight: object
    requested_style: str
    selected_family: str | None
    actual_weight: int | None
    actual_style: str | None
    original_source: str | None
    usable_file: str | None
    source: str | None
    sha256: str | None
    collection_index: int
    version: str | None
    status: str
    reason: str | None
    missing_glyphs: tuple[str, ...]
    fallback: bool
    fallback_candidates: tuple[str, ...]
    face: str | None
    weight_ok: bool
    style_ok: bool
    glyphs_checked: bool
    ok: bool
    renderers: tuple[tuple[str, bool, str | None], ...] = ()

    def to_dict(self) -> dict:
        """Existing JSON fields, plus the identity fields added with this result."""
        renderers = {
            name: {"compatible": compatible, "reason": reason}
            for name, compatible, reason in self.renderers
        }
        return {
            "requested_alias": self.requested_alias,
            "requested_family": self.requested_family,
            "requested_weight": self.requested_weight,
            "requested_style": self.requested_style,
            "alias": self.requested_alias,
            "family": self.selected_family,
            "selected_family": self.selected_family,
            "weight": self.requested_weight,
            "style": self.requested_style,
            "actual_weight": self.actual_weight,
            "actual_style": self.actual_style,
            "path": self.original_source,
            "original_source": self.original_source,
            "file": self.usable_file,
            "usable_file": self.usable_file,
            "source": self.source,
            "sha256": self.sha256,
            "collection_index": self.collection_index,
            "version": self.version,
            "status": self.status,
            "substitution_status": self.status,
            "reason": self.reason,
            "substitution_reason": self.reason,
            "fallback": self.fallback,
            "fallback_reason": self.reason if self.fallback else None,
            "fallback_candidates": list(self.fallback_candidates),
            "face": self.face,
            "weight_ok": self.weight_ok,
            "style_ok": self.style_ok,
            "glyphs_missing": list(self.missing_glyphs),
            "missing_glyphs": list(self.missing_glyphs),
            "glyphs_checked": self.glyphs_checked,
            "ok": self.ok,
            "renderers": renderers,
        }
