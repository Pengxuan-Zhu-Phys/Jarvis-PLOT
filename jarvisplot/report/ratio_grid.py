"""Resolve the rectRatio specimen against the report's actual page grid."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from .axis_sides import AxisSide, SIDES, resolve_side
from .boxes import Box, contains, overlaps
from .contracts import validate_schema
from .diagnostics import Diagnostic, ReportFailure
from .geometry import Frame
from .jsonio import read_json


def _span(
    address: str | int, count: int, cells: int, cell: float, gutter: float
) -> tuple[float, float]:
    """Resolve a schema-checked address and count the gutter as one step.

    An axis repeats N cells followed by a gutter. Boundary N is the
    near edge of the gutter. Boundary 0 of the next module is its far edge.
    """
    if isinstance(address, str):
        module, offset = map(int, address[1:].split("."))
    else:
        module, offset = divmod(address, cells + 1)
    pitch = cells * cell + gutter
    start = module * pitch + offset * cell
    crossed, end = divmod(offset + count, cells + 1)
    stop = (module + crossed) * pitch + end * cell
    return start, stop - start


@dataclass(frozen=True)
class RatioLayout:
    path: Path
    frame: Frame
    slots: dict[str, Box]
    spec: dict[str, dict[str, Any]]
    appearance: dict[str, Any]
    sizes: dict[str, str]

    sides: dict[str, dict[str, AxisSide]]

    def require(self, condition, cid, message, field=""):
        if not condition:
            pointer = f"/components/{cid}" + (f"/{field}" if field else "")
            raise ReportFailure(
                (
                    Diagnostic(
                        "REPORT_FIGURE_LAYOUT",
                        f"{cid} {message}",
                        source=str(self.path),
                        role=cid,
                        pointer=pointer,
                        card_pointer=pointer,
                    ),
                )
            )

    def operations(self, width, height, fonts, view):
        from .ratio_artwork import RatioArtwork

        return RatioArtwork(self, fonts).operations(width, height, view)

    def dimensions(self, components):
        for cid in components:
            self.require(cid in self.slots, cid, "is missing from the figure card.")
            item = self.spec[cid]
            name = item.get("label", "")
            parent = item["parent"]
            position = f"{item['x']} {item['y']}"
            if parent and parent != "FG01":
                position = f"{parent} +({item['x']:g}, {item['y']:g})"
            yield (
                f"{cid}  {name}".rstrip(),
                position,
                self.sizes[cid],
            )

    def axis_rows(self, panels):
        for panel in panels:
            self.require(panel in self.sides, panel, "has no Cartesian sides.")
            for side in self.sides[panel].values():
                yield side.row()

    def bind_sides(self):
        # The specimen supplies the physical scale and its default locators.
        # Both X sides share the transform, never their artist settings.
        x = {
            "major": range(100, 161, 10),
            "minor": [v for v in range(100, 161, 2) if v % 10],
        }
        y = {
            "major": range(0, 201, 40),
            "minor": [v for v in range(0, 201, 10) if v % 40],
        }
        ratio = {
            "major": (0.5, 1.0, 1.5),
            "minor": [v / 10 for v in range(4, 17) if v % 5],
        }
        bands = {
            ("AX01", "left"): ("YT01", "YN01"),
            ("RA01", "left"): ("RT01", "RN01"),
            ("RA01", "bottom"): ("XT01", "XN01"),
        }
        for panel, limits, values in (
            ("AX01", (0, 200), y),
            ("RA01", (0.35, 1.65), ratio),
        ):
            self.sides[panel] = {}
            for name in SIDES:
                horizontal = name in ("top", "bottom")
                side = resolve_side(
                    self,
                    panel,
                    name,
                    (100, 160) if horizontal else limits,
                    x if horizontal else values,
                    bands.get((panel, name), (None, None)),
                )
                self.sides[panel][name] = side
                depth = side.box.h if horizontal else side.box.w
                inside = max(side.major.reach[0], side.minor.reach[0])
                self.require(
                    inside <= depth
                    and (not side.frame.visible or side.frame.stroke <= depth),
                    panel,
                    f"{name} extends through its panel.",
                    f"sides/{name}",
                )
                if side.frame.visible and panel == "AX01":
                    legend = self.slots["LG01"]
                    available = {
                        "top": legend.y - side.box.y,
                        "bottom": side.box.bottom - legend.bottom,
                        "left": legend.x - side.box.x,
                        "right": side.box.right - legend.right,
                    }
                    self.require(
                        side.frame.stroke <= available[name],
                        panel,
                        f"{name} frame overlaps LG01.",
                        f"sides/{name}/frame",
                    )
                if side.tick_slot:
                    band = self.slots[side.tick_slot]
                    self.require(
                        side.outward <= (band.h if horizontal else band.w),
                        panel,
                        f"{name} ticks exceed {side.tick_slot}.",
                        f"sides/{name}",
                    )
        reach = self.sides["AX01"]["bottom"].outward + self.sides["RA01"]["top"].outward
        self.require(
            reach <= self.frame.gutter,
            "AX01",
            f"bottom and RA01 top ticks need {reach:g} pt in a {self.frame.gutter:g} pt gutter.",
            "sides/bottom",
        )

    def validate(self):
        boxes = self.slots
        for cid, slot in boxes.items():
            parent = self.spec[cid]["parent"]
            if parent:
                self.require(
                    contains(boxes[parent], slot), cid, f"extends beyond {parent}."
                )
        for left, right in combinations(boxes, 2):
            if self.spec[left]["parent"] != self.spec[right]["parent"]:
                continue
            if {left, right} == {"DT01", "LG01"}:
                continue
            self.require(
                not overlaps(boxes[left], boxes[right]), left, f"overlaps {right}."
            )
        a, r = boxes["AX01"], boxes["RA01"]
        self.require(
            (a.x, a.w) == (r.x, r.w), "RA01", "must share the X bounds of AX01."
        )
        self.require(
            r.y - a.bottom == self.frame.gutter,
            "RA01",
            "must follow AX01 by one gutter.",
        )
        for cid, panel in (("DT01", a), ("RD01", r)):
            self.require(boxes[cid] == panel, cid, "must match its viewport.")
        for cid, panel in (("YT01", a), ("RT01", r)):
            k = boxes[cid]
            self.require(
                (k.right, k.y, k.h) == (panel.x, panel.y, panel.h),
                cid,
                "must touch its axis.",
            )
        x = boxes["XT01"]
        self.require(
            (x.x, x.y, x.w) == (r.x, r.bottom, r.w), "XT01", "must touch RA01."
        )
        self.require(boxes["IC01"].w == boxes["IC01"].h, "IC01", "must be square.")
        keys = {v["key"] for v in self.spec.values() if v["kind"] == "LegendEntry"}
        self.require(len(keys) == 3, "LG01", "needs three distinct entries.")


def _extent(value, mark, cells, phase):
    """Return step count and canonical size. Continuous grids have no phase."""
    if isinstance(value, str):
        modules, rest = value.removesuffix("G").split(mark)
        count = int(modules) * cells + int(rest)
        # Only gaps before the last cell are implicit. A trailing gap
        # must be requested and must actually exist at that boundary.
        crossed = (phase + count - 1) // cells if phase is not None and count else 0
        steps = count + crossed + int(value.endswith("G"))
    else:
        steps = int(value)
    gaps, end = divmod(phase + steps, cells + 1) if phase is not None else (0, 0)
    modules, rest = divmod(steps - gaps, cells)
    tail = "G" if gaps and end == 0 else ""
    return steps, f"{modules}{mark}{rest}{tail}"


def resolve_slots(spec, grid, require):
    """Resolve nested modular and continuous grids for prototypes and YAML figures."""
    mw, mh, cell, gutter = grid
    nx, ny = int(mw / cell), int(mh / cell)
    slots, sizes, visiting = {}, {}, set()
    # Keep modular origins in boundary steps. Offsets inside an axis or
    # tick group must inherit the figure's gutter locations.
    origins = {}

    def resolve(cid):
        if cid in slots:
            return
        if cid in visiting or cid not in spec:
            raise ValueError(f"Missing or cyclic component {cid}")
        visiting.add(cid)
        item = spec[cid]
        parent = item["parent"]
        if parent:
            resolve(parent)
        group = spec.get(parent, {})
        continuous = group.get("child_grid") == "continuous"

        def axis(index, key, size, mark, cells):
            offset = item[key]
            if continuous:
                box = slots[parent]
                inset = group.get("child_offset_pt", (0, 0))[index]
                start = (box.x, box.y)[index] + inset + offset * cell
                phase = origin = None
            elif isinstance(offset, str):
                module, phase = map(int, offset[1:].split("."))
                origin = module * (cells + 1) + phase
            else:
                origin = origins[parent][index] + int(offset)
                phase = origin % (cells + 1)
            value = item[size]
            steps, name = _extent(value, mark, cells, phase)
            require(
                steps > 0 and (not isinstance(value, str) or name == value),
                cid,
                f"has invalid {size}={value} at this grid position.",
            )
            if continuous:
                length = steps * cell
            else:
                start, length = _span(origin, steps, cells, cell, gutter)
            return start, length, origin, name

        x, w, ox, width = axis(0, "x", "w", "C", nx)
        y, h, oy, height = axis(1, "y", "h", "R", ny)
        visiting.remove(cid)
        origins[cid] = (ox, oy)
        slots[cid] = Box(x, y, w, h)
        sizes[cid] = f"{width} × {height}"

    for cid in spec:
        resolve(cid)
    return slots, sizes


def load_ratio(path: Path, frame: Frame) -> RatioLayout:
    raw = read_json(path)
    validate_schema(raw, "rectRatio.schema.json", str(path))
    spec = raw["components"]
    layout = RatioLayout(path, frame, {}, spec, raw["appearance"], {}, {})
    grid = (frame.module_w, frame.module_h, frame.cell, frame.gutter)
    slots, sizes = resolve_slots(spec, grid, layout.require)
    layout.slots.update(slots)
    layout.sizes.update(sizes)
    layout.validate()
    layout.bind_sides()
    return layout
