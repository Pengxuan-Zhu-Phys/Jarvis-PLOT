"""JSON loading for report cards.

The loader rejects duplicate keys, non-finite numbers, and paths that
escape the owning directory. It never evaluates expressions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .diagnostics import Diagnostic, ReportFailure


class _DuplicateKey(ValueError):
    def __init__(self, key: str):
        self.key = key
        super().__init__(key)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKey(key)
        obj[key] = value
    return obj


def _reject_nonfinite(value: Any, pointer: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Non-finite number at {pointer or '/'}.",
            pointer=pointer or "/",
            actual=value,
        ),))
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_nonfinite(item, f"{pointer}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite(item, f"{pointer}/{index}")


def read_json(path: Path) -> Any:
    """Read one JSON document from disk."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_MISSING_FILE",
            f"Cannot read {path}: {exc.strerror or exc}.",
            source=str(path),
        ),)) from exc
    try:
        data = json.loads(text, object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except _DuplicateKey as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_DUPLICATE_KEY",
            f"Duplicate JSON key {exc.key!r}.",
            source=str(path),
            pointer=f"/{exc.key}",
            actual=exc.key,
        ),)) from exc
    except json.JSONDecodeError as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_SCHEMA",
            f"Invalid JSON in {path.name}: {exc.msg}.",
            source=str(path),
            pointer=f"line {exc.lineno}",
            actual=exc.msg,
        ),)) from exc
    _reject_nonfinite(data, "")
    return data


def _reject_constant(token: str) -> None:
    raise ReportFailure((Diagnostic(
        "REPORT_INVALID_FIELD",
        f"JSON constant {token} is not a finite number.",
        actual=token,
    ),))


def resolve_under(owner: Path, relative: str, *, source: str, pointer: str, root: Path | None = None) -> Path:
    """Resolve a relative path and reject escapes, including symlink escapes.

    ``root`` is the highest directory the reference may enter. It defaults to
    ``owner``. A ``..`` segment is accepted only when the resolved file remains
    inside that root.
    """
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            "A card path must be a relative path inside its owner directory.",
            source=source,
            pointer=pointer,
            actual=relative,
        ),))
    path = Path(relative)
    if path.is_absolute():
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            f"Path {relative!r} must be relative.",
            source=source,
            pointer=pointer,
            actual=relative,
        ),))
    base = (root or owner).resolve()
    try:
        target = (owner / path).resolve()
    except OSError as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            f"Cannot resolve {relative!r}: {exc}.",
            source=source,
            pointer=pointer,
            actual=relative,
        ),)) from exc
    if not target.is_relative_to(base):
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            f"Path {relative!r} resolves outside {base}.",
            source=source,
            pointer=pointer,
            actual=str(target),
        ),))
    if not target.is_file():
        raise ReportFailure((Diagnostic(
            "REPORT_MISSING_FILE",
            f"Missing file {relative!r}.",
            source=source,
            pointer=pointer,
            actual=str(target),
        ),))
    return target


def canonical_bytes(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
