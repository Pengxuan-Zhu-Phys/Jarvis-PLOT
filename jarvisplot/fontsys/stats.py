"""Operation counts for font caching. Ordinary rendering does not print these.

The benchmark and the performance tests read the counters. They are process
local, and a caller can reset them around one measurement.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass


@dataclass
class FontCounters:
    sha256_count: int = 0
    bytes_hashed: int = 0
    metadata_parse_count: int = 0
    collection_extraction_count: int = 0
    registry_read_count: int = 0
    compatibility_probe_count: int = 0
    font_resolution_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


_LOCK = threading.Lock()
_COUNTERS = FontCounters()


def reset_stats() -> None:
    """Zero the counters. File caches themselves are left in place."""
    global _COUNTERS
    with _LOCK:
        _COUNTERS = FontCounters()


def snapshot() -> dict:
    """A copy of the counters, plus cache sizes when the caches are loaded."""
    with _LOCK:
        payload = asdict(_COUNTERS)
    payload["cache_entries"] = _cache_entries()
    return payload


def record(name: str, count: int = 1) -> None:
    with _LOCK:
        current = getattr(_COUNTERS, name)
        setattr(_COUNTERS, name, current + count)


def record_hash(nbytes: int) -> None:
    with _LOCK:
        _COUNTERS.sha256_count += 1
        _COUNTERS.bytes_hashed += int(nbytes)


def _cache_entries() -> dict:
    entries = {
        "file_identity": 0,
        "metadata": 0,
        "glyph_coverage": 0,
        "extraction": 0,
        "resolution": 0,
        "compatibility": 0,
        "registry": 0,
    }
    try:
        from . import faces

        entries["file_identity"] = len(faces._SHA)
        entries["metadata"] = len(faces._META)
        entries["glyph_coverage"] = len(faces._CMAP)
        entries["extraction"] = len(faces._EXTRACTED)
    except Exception:
        pass
    try:
        from . import resolver

        entries["resolution"] = len(resolver._RESOLVE)
    except Exception:
        pass
    try:
        from . import adapters

        entries["compatibility"] = len(adapters._COMPAT)
    except Exception:
        pass
    try:
        from . import registry

        entries["registry"] = 0 if registry._REG_DATA is None else 1
    except Exception:
        pass
    return entries
