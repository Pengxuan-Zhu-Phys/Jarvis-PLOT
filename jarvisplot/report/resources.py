"""Locations of packaged report cards and schemas."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from .diagnostics import Diagnostic, ReportFailure

_PACKAGE = "jarvisplot"


def _path(*parts: str) -> Path:
    node = files(_PACKAGE).joinpath(*parts)
    path = Path(str(node))
    if not path.exists():
        raise ReportFailure((Diagnostic(
            "REPORT_MISSING_FILE",
            f"Packaged resource {'/'.join(parts)} is not installed.",
            source=str(path),
        ),))
    return path


def fixture_root() -> Path:
    """Packaged copy of the report contract fixtures."""
    return _path("cards", "report")


def schema_path(name: str) -> Path:
    return _path("schema", "report", name)


def packaged_icon() -> Path | None:
    candidate = Path(str(files(_PACKAGE).joinpath("cards", "icons", "JarvisHEP.png")))
    if candidate.is_file():
        return candidate
    local = fixture_root() / "JarvisHEP.png"
    return local if local.is_file() else None


def read_schema(name: str) -> dict:
    import json

    return json.loads(schema_path(name).read_text(encoding="utf-8"))
