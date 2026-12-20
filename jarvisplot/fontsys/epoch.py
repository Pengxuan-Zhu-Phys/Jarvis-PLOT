"""Process-local generation for font caches.

The counter moves when the card, the managed library, or JARVIS_HOME changes.
Scientific caches are not part of this module.
"""
from __future__ import annotations

_EPOCH = 0
_HOME: str | None = None
_CARD = None


def bump_font_epoch() -> int:
    """Invalidate font memoization after a configuration change."""
    global _EPOCH
    _EPOCH += 1
    return _EPOCH


def font_generation() -> tuple[int, str]:
    """Return ``(epoch, JARVIS_HOME)``. A home change advances the epoch."""
    global _EPOCH, _HOME, _CARD
    from .registry import jarvis_home

    root = jarvis_home()
    home = str(root)
    # Another CLI process can replace or reset the card without touching
    # this process's counter or the previously selected font file.
    try:
        info = (root / "plot-fonts.json").stat()
        card = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
    except FileNotFoundError:
        card = None
    if _HOME is not None and (_HOME != home or _CARD != card):
        _EPOCH += 1
    _HOME, _CARD = home, card
    return _EPOCH, home
