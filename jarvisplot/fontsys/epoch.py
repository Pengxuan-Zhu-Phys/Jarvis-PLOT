"""Process-local generation for font caches.

The counter moves when the card, the managed library, or JARVIS_HOME changes.
Scientific caches are not part of this module.
"""
from __future__ import annotations

_EPOCH = 0
_HOME: str | None = None


def bump_font_epoch() -> int:
    """Invalidate font memoization after a configuration change."""
    global _EPOCH
    _EPOCH += 1
    return _EPOCH


def font_generation() -> tuple[int, str]:
    """Return ``(epoch, JARVIS_HOME)``. A home change advances the epoch."""
    global _EPOCH, _HOME
    from .registry import jarvis_home

    home = str(jarvis_home())
    if _HOME != home:
        if _HOME is not None:
            _EPOCH += 1
        _HOME = home
    return _EPOCH, home
