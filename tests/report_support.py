"""Helpers for the report acceptance tests.

Tests edit copies. The packaged fixtures stay unchanged.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from jarvisplot.report.diagnostics import ReportFailure


def tree(tmp_path: Path) -> Path:
    from jarvisplot.report.resources import fixture_root

    dest = tmp_path / "report"
    shutil.copytree(fixture_root(), dest)
    return dest


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def edit(path: Path, mutate) -> None:
    data = load(path)
    mutate(data)
    save(path, data)


def blocks(data):
    def walk(items):
        for block in items:
            yield block
            for column in block.get("children") or []:
                if isinstance(column, dict):
                    yield from walk(column.get("blocks") or [])

    yield from walk(data["blocks"])


def find(data, cid: str) -> dict:
    for block in blocks(data):
        if block.get("cid") == cid:
            return block
    raise KeyError(cid)


def placed(plan, cid: str):
    for block in plan.blocks:
        if block.cid == cid:
            return block
    raise KeyError(cid)


def geometry(plan):
    return tuple((block.cid, block.x, block.y, block.w, block.h) for block in plan.blocks)


def codes(exc: ReportFailure) -> set[str]:
    return {item.code for item in exc.diagnostics}


def content_stream(data: bytes) -> bytes:
    """Return the first page's uncompressed content stream.

    Page compression keeps the report markers inside the Flate stream, so
    comparisons have to read the decoded operators.
    """
    from io import BytesIO

    from pypdf import PdfReader

    contents = PdfReader(BytesIO(data)).pages[0].get_contents()
    if contents is None:
        raise ValueError("PDF page has no content stream")
    return contents.get_data()


def body_stream(data: bytes) -> bytes:
    raw = content_stream(data)
    start = raw.index(b"% BEGIN REPORT CONTENT")
    end = raw.index(b"% END REPORT CONTENT")
    return raw[start:end]
