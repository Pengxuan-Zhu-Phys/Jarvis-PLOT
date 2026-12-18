"""One acceptance decision for a resolved face.

Figure, report and flowchart rendering all ask this module whether a
resolution may be drawn. A usable file is not by itself acceptance.
"""
from __future__ import annotations

from dataclasses import dataclass


class FontResolutionError(ValueError):
    """The requested face cannot be drawn. Callers must not pick another file."""

    def __init__(self, message: str, *, decision: "ResolutionDecision | None" = None):
        super().__init__(message)
        self.decision = decision


@dataclass(frozen=True)
class ResolutionDecision:
    """Whether one renderer may use a resolved face."""

    accepted: bool
    status: str
    reason: str | None
    strict: bool
    renderer: str | None
    glyph_fallback: bool
    compatibility: dict | None = None

    def to_dict(self) -> dict:
        payload = {
            "accepted": self.accepted,
            "status": self.status,
            "reason": self.reason,
            "strict": self.strict,
            "renderer": self.renderer,
            "glyph_fallback": self.glyph_fallback,
        }
        if self.compatibility is not None:
            payload["compatibility"] = self.compatibility
        return payload


def evaluate_resolution(resolved: dict, *, renderer: str | None = None, strict: bool = False,
                        glyph_fallback: bool = False) -> ResolutionDecision:
    """Accept EXACT, declared FALLBACK, and policy-permitted SUBSTITUTED faces.

    MISSING is never accepted. Strict mode accepts only EXACT. A per-glyph
    fallback is not EXACT. Renderer compatibility is consulted only for the
    renderer that is about to draw, and a missing adapter does not pass.
    """
    status = str(resolved.get("status") or "MISSING")
    reason = resolved.get("reason")
    if glyph_fallback and status == "EXACT":
        status = "FALLBACK"
        extra = resolved.get("glyph_fallback_reason") or "Glyphs missing from the primary face are covered by a fallback."
        reason = extra if not reason else f"{reason}; {extra}"
    missing = list(resolved.get("glyphs_missing") or resolved.get("missing_glyphs") or [])
    accepted = status in {"EXACT", "FALLBACK", "SUBSTITUTED"} and not missing
    if status == "MISSING" or missing:
        accepted = False
    if resolved.get("weight_ok") is False and status != "SUBSTITUTED":
        accepted = False
    if resolved.get("style_ok") is False and status not in {"SUBSTITUTED", "FALLBACK"}:
        accepted = False
    if strict and status != "EXACT":
        accepted = False
    compatibility = None
    if renderer:
        info = (resolved.get("renderers") or {}).get(renderer)
        if not isinstance(info, dict):
            from .adapters import compatibility_for

            info = compatibility_for(renderer, resolved)
        compatibility = info
        if info.get("compatible") is False or info.get("missing_adapter"):
            accepted = False
            if info.get("reason"):
                reason = info["reason"] if not reason else f"{reason}; {info['reason']}"
    if not resolved.get("file") and not resolved.get("usable_file") and not resolved.get("path"):
        accepted = False
    return ResolutionDecision(
        accepted=accepted,
        status=status,
        reason=reason,
        strict=strict,
        renderer=renderer,
        glyph_fallback=glyph_fallback or status == "FALLBACK" and bool(resolved.get("glyph_fallback")),
        compatibility=compatibility,
    )


def require_face(family: str, weight="normal", style: str = "normal", *, renderer: str | None = None) -> dict:
    """Resolve one face and refuse a decision the renderer must not draw."""
    from .resolver import resolve_font

    probes = None if renderer is None else (renderer,)
    found = resolve_font(family, weight, style, renderers=probes)
    decision = evaluate_resolution(found, renderer=renderer)
    if not decision.accepted or not found.get("file"):
        message = decision.reason or f"{family} is not an acceptable {weight} {style} face."
        raise FontResolutionError(message, decision=decision)
    return found
