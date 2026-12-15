"""Approved A4 publication grid.

Python reads the frame document and applies the grid formulas. The
validator accepts only the approved A4 constants, so a caller cannot
silently reuse an older column size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .diagnostics import Diagnostic, ReportFailure
from .jsonio import read_json

MM_PER_INCH = 25.4
PT_PER_INCH = 72.0

APPROVED = {
    "schema": "jarvisplot.design-frame/draft-1",
    "paper": "A4",
    "unit": "pt",
    "anchor": "top-left",
    "columns": 12,
    "rows": 22,
    "module": (40, 30),
    "cell": 5,
    "gutter": 3,
    "dimension_end": "bar",
}


def mm_to_pt(mm: float) -> float:
    return mm * PT_PER_INCH / MM_PER_INCH


def paper_size(name: str) -> tuple[float, float]:
    if name != "A4":
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Unsupported paper {name!r}.",
            actual=name,
            expected="A4",
        ),))
    return mm_to_pt(210), mm_to_pt(297)


@dataclass(frozen=True)
class Frame:
    """Physical page metrics. The origin is the content area's upper left."""

    source: str
    paper_w: float
    paper_h: float
    content_w: float
    content_h: float
    margin_x: float
    margin_y: float
    columns: int
    rows: int
    module_w: float
    module_h: float
    cell: float
    gutter: float
    pitch_x: float
    pitch_y: float
    title: str
    subtitle: str
    icon: str
    icon_path: str
    column_prefix: str
    column_sides: tuple[str, ...]
    row_prefix: str
    row_sides: tuple[str, ...]
    cap_pt: float
    footer_labels: tuple[tuple[str, str], ...]
    components: str
    folder: str

    def column_width(self, span: int) -> float:
        return self.pitch_x * span - self.gutter

    def figure_height(self, cells_high: int) -> float:
        """Height of ``cells_high`` cells measured from the top of a module."""
        if cells_high < 1:
            raise ReportFailure((Diagnostic(
                "REPORT_INVALID_FIELD",
                "A figure height needs at least one cell.",
                actual=cells_high,
                unit="cell",
            ),))
        per_module = int(self.module_h / self.cell)
        gutters = math.floor((cells_high - 1) / per_module)
        return self.cell * cells_high + self.gutter * gutters


def _require(data: dict[str, Any], key: str, expected: Any, source: str) -> Any:
    actual = data.get(key, None)
    if actual != expected:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Frame field {key} must be {expected!r}.",
            source=source,
            pointer=f"/{key}",
            expected=expected,
            actual=actual,
        ),))
    return actual


def load_frame(path: Path) -> tuple[Frame, dict[str, Any]]:
    """Load an A4 frame and return its metrics plus the raw document."""
    raw = read_json(path)
    source = str(path)
    from .contracts import validate_schema

    validate_schema(raw, "frame.schema.json", source)
    if not isinstance(raw, dict):
        raise ReportFailure((Diagnostic(
            "REPORT_SCHEMA",
            "A frame document must be a JSON object.",
            source=source,
        ),))
    allowed = {
        "schema", "id", "paper", "unit", "grid", "anchor", "title", "subtitle",
        "icon", "guides", "footer", "components",
    }
    unknown = set(raw) - allowed
    if unknown:
        name = sorted(unknown)[0]
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            f"Unknown frame field {name!r}.",
            source=source,
            pointer=f"/{name}",
            actual=name,
        ),))
    for key in allowed - {"id"}:
        if key not in raw:
            raise ReportFailure((Diagnostic(
                "REPORT_SCHEMA",
                f"Frame is missing {key!r}.",
                source=source,
                pointer=f"/{key}",
                expected=key,
            ),))
    _require(raw, "schema", APPROVED["schema"], source)
    _require(raw, "paper", APPROVED["paper"], source)
    _require(raw, "unit", APPROVED["unit"], source)
    _require(raw, "anchor", APPROVED["anchor"], source)
    grid = raw["grid"]
    if not isinstance(grid, dict):
        raise ReportFailure((Diagnostic("REPORT_SCHEMA", "Frame grid must be an object.", source=source, pointer="/grid"),))
    columns = grid.get("columns")
    rows = grid.get("rows")
    module = grid.get("module")
    cell = grid.get("cell")
    gutter = grid.get("gutter")
    if (columns, rows) != (APPROVED["columns"], APPROVED["rows"]):
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Only the approved 12 by 22 A4 grid is supported.",
            source=source,
            pointer="/grid",
            expected=[12, 22],
            actual=[columns, rows],
        ),))
    if tuple(module) != APPROVED["module"] or (cell, gutter) != (APPROVED["cell"], APPROVED["gutter"]):
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Frame modules, cells, or gutters differ from the approved grid.",
            source=source,
            pointer="/grid",
            expected={"module": [40, 30], "cell": 5, "gutter": 3},
            actual={"module": module, "cell": cell, "gutter": gutter},
        ),))
    guides = raw["guides"]
    dimensions = guides.get("dimensions", {})
    if dimensions.get("end") != APPROVED["dimension_end"]:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Dimension ends must be bars.",
            source=source,
            pointer="/guides/dimensions/end",
            expected="bar",
            actual=dimensions.get("end"),
        ),))
    cap = dimensions.get("cap_pt")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Dimension cap length must be a positive number of points.",
            source=source,
            pointer="/guides/dimensions/cap_pt",
            actual=cap,
            unit="pt",
        ),))
    column = guides.get("column", {})
    row = guides.get("row", {})
    column_sides = tuple(column.get("sides", []))
    row_sides = tuple(row.get("sides", []))
    if len(set(column_sides)) != len(column_sides) or not set(column_sides) <= {"top", "bottom"}:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Column ruler sides must be top and bottom without duplicates.",
            source=source,
            pointer="/guides/column/sides",
            actual=list(column_sides),
        ),))
    if len(set(row_sides)) != len(row_sides) or not set(row_sides) <= {"left", "right"}:
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "Row ruler sides must be left and right without duplicates.",
            source=source,
            pointer="/guides/row/sides",
            actual=list(row_sides),
        ),))
    footer = raw["footer"]
    if not isinstance(footer, list) or not footer:
        raise ReportFailure((Diagnostic("REPORT_SCHEMA", "Frame footer must list its fields.", source=source, pointer="/footer"),))
    labels: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(footer):
        if not isinstance(item, dict) or set(item) != {"id", "label"}:
            raise ReportFailure((Diagnostic(
                "REPORT_INVALID_FIELD",
                "Each footer entry needs an id and a label.",
                source=source,
                pointer=f"/footer/{index}",
                actual=item,
            ),))
        if item["id"] in seen:
            raise ReportFailure((Diagnostic(
                "REPORT_DUPLICATE_CID",
                f"Duplicate footer field {item['id']!r}.",
                source=source,
                pointer=f"/footer/{index}/id",
                actual=item["id"],
            ),))
        seen.add(item["id"])
        labels.append((str(item["id"]), str(item["label"])))
    paper_w, paper_h = paper_size(raw["paper"])
    pitch_x = module[0] + gutter
    pitch_y = module[1] + gutter
    content_w = columns * pitch_x - gutter
    content_h = rows * pitch_y - gutter
    margin_x = (paper_w - content_w) / 2
    margin_y = (paper_h - content_h) / 2
    icon_name = str(raw["icon"])
    icon_path = _icon_path(path.parent, icon_name, source)
    frame = Frame(
        source=source,
        paper_w=paper_w,
        paper_h=paper_h,
        content_w=content_w,
        content_h=content_h,
        margin_x=margin_x,
        margin_y=margin_y,
        columns=columns,
        rows=rows,
        module_w=module[0],
        module_h=module[1],
        cell=float(cell),
        gutter=float(gutter),
        pitch_x=float(pitch_x),
        pitch_y=float(pitch_y),
        title=str(raw["title"]),
        subtitle=str(raw["subtitle"]),
        icon=icon_name,
        icon_path=icon_path,
        column_prefix=str(column.get("prefix", "C")),
        column_sides=column_sides,
        row_prefix=str(row.get("prefix", "R")),
        row_sides=row_sides,
        cap_pt=float(cap),
        footer_labels=tuple(labels),
        components=str(raw["components"]),
        folder=str(path.parent),
    )
    return frame, raw


def _icon_path(folder: Path, name: str, source: str) -> str:
    from .resources import packaged_icon

    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            "The frame icon must be a local file name.",
            source=source,
            pointer="/icon",
            actual=name,
        ),))
    local = (folder / name).resolve()
    if local.is_file() and local.is_relative_to(folder.resolve()):
        return str(local)
    packaged = packaged_icon()
    if packaged is not None and packaged.is_file():
        return str(packaged)
    raise ReportFailure((Diagnostic(
        "REPORT_MISSING_FILE",
        f"Missing icon {name!r}. Place it beside the frame or use the packaged icon.",
        source=source,
        pointer="/icon",
        actual=name,
    ),))
