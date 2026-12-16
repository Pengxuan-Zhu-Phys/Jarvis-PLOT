"""Bind ordered legend handles to continuous group, item, symbol and text slots."""

from dataclasses import dataclass
import math
import re

from ...report.boxes import Box, contains
from ...report.ratio_grid import _extent
from .geometry import merge


def _units(value, mark, cells):
    """Read a canonical continuous span. Frame padding and group gaps are separate."""
    match = re.fullmatch(rf"(0|[1-9]\d*){mark}(\d+)", str(value))
    if match:
        blocks, tail = map(int, match.groups())
        count = blocks * cells + tail
        if count and _extent(count, mark, cells, None)[1] == value:
            return count
    raise ValueError(f"LG01: invalid continuous {mark} span {value!r}")


@dataclass(frozen=True)
class LegendComponent:
    node: dict
    groups: list
    symbol: int
    row: int
    heading: int

    @classmethod
    def from_card(cls, node, library, grid):
        defaults = library["legend_defaults"]
        extra = (
            node.keys()
            - defaults.keys()
            - {"kind", "parent", "label", "color", "tag_edge"}
        )
        if extra:
            raise ValueError(f"LG01: unknown fields {sorted(extra)}")
        cfg = merge(defaults, node)
        if cfg["anchor"] not in (
            "upper left",
            "upper right",
            "lower left",
            "lower right",
        ):
            raise ValueError("LG01: expected a corner anchor")
        if any(type(cfg[k]) is not int or cfg[k] < 0 for k in ("x", "y")):
            raise ValueError("LG01: expected non-negative grid insets")
        if cfg["gutter_pt"] == "grid":
            cfg["gutter_pt"] = grid.gutter
        gap = cfg["gutter_pt"]
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
            raise ValueError("LG01: invalid gutter_pt")
        nx, ny = int(grid.module_w / grid.cell), int(grid.module_h / grid.cell)
        symbol = _units(cfg["symbol_width"], "C", nx)
        row = _units(cfg["item_height"], "R", ny)
        heading = _units(cfg["title_height"], "R", ny)
        if not isinstance(cfg["groups"], list) or not cfg["groups"]:
            raise ValueError("LG01: at least one group is required")
        groups = []
        seen = set()
        for i, group in enumerate(cfg["groups"], 1):
            if not isinstance(group, dict) or group.keys() - {"title", "items", "w"}:
                raise ValueError(f"GP{i:02d}: expected title, items or w")
            width = _units(group.get("w", cfg["group_width"]), "C", nx)
            if width <= symbol:
                raise ValueError(f"GP{i:02d}: group must be wider than its symbol")
            title = group.get("title", "")
            if not isinstance(title, str):
                raise ValueError(f"GP{i:02d}: title must be a string")
            items = group.get("items")
            if "items" in group:
                if not isinstance(items, list) or not items:
                    raise ValueError(
                        f"GP{i:02d}: expected a non-empty list of item CIDs"
                    )
                for cid in items:
                    if not isinstance(cid, str) or not re.fullmatch(
                        r"LI(?:0[1-9]|[1-9]\d+)", cid
                    ):
                        raise ValueError(f"GP{i:02d}: invalid item CID {cid!r}")
                    if cid in seen:
                        raise ValueError(f"GP{i:02d}: duplicate item {cid}")
                    seen.add(cid)
            elif i != len(cfg["groups"]):
                raise ValueError(f"GP{i:02d}: only the last group may omit items")
            groups.append((width, title, items))
        return cls(cfg, groups, symbol, row, heading)

    def _bind_groups(self, count, native_title):
        """Assign each entry once, preserving native order in the catch-all group."""
        remaining = dict.fromkeys(f"LI{i:02d}" for i in range(1, count + 1))
        columns = []
        for i, (width, title, items) in enumerate(self.groups, 1):
            if items is None:
                items = list(remaining)
            if not items:
                raise ValueError(f"GP{i:02d}: no legend items remaining")
            for cid in items:
                if cid not in remaining:
                    raise ValueError(f"GP{i:02d}: unknown legend item {cid}")
                del remaining[cid]
            if len(self.groups) == 1 and not title:
                title = native_title
            height = len(items) * self.row + (self.heading if title else 0)
            columns.append((width, height, title, items))
        if remaining:
            raise ValueError(f"LG01: unassigned items {', '.join(remaining)}")

        return columns

    def resolve(self, plan, count, native_title=""):
        """Only the final, merged legend knows how many entries the plot contains."""
        cfg = self.node
        parent = cfg["parent"]
        panel = plan["components"][parent]["box"]
        mw, mh, cell, gap = plan["grid"]
        nx, ny = int(mw / cell), int(mh / cell)
        columns = self._bind_groups(count, native_title)
        width = sum(col[0] for col in columns)
        height = max(col[1] for col in columns)
        spacing = cfg["gutter_pt"]
        # Adjacent groups share a single gutter. The frame contributes one
        # further gutter at each end and one above and below the tallest group.
        total = width * cell + (len(columns) + 1) * spacing
        depth = height * cell + 2 * spacing
        vertical, horizontal = cfg["anchor"].split()
        dx, dy = cfg["x"] * cell, cfg["y"] * cell
        left = panel.x + dx if horizontal == "left" else panel.right - total - dx
        top = panel.y + dy if vertical == "upper" else panel.bottom - depth - dy
        root = Box(left, top, total, depth)
        if not contains(panel, root):
            raise ValueError(f"LG01 exceeds {parent}")
        records = {}

        def gap_label(n):
            if not n or not spacing:
                return ""
            return f" {n}G" if spacing == gap else f" {n * spacing:g}pt"

        def add(
            cid, kind, label, owner, origin, size, *, gaps=0, edge="inside", **extra
        ):
            x, y = origin
            w, h = size
            if cid == "LG01":
                box = root
                anchor = vertical[0].upper() + horizontal[0].upper()
                position = f"{parent} {anchor}({x},{y})"
                if spacing:
                    position += f"{gap_label(len(columns) + 1)}×{gap_label(2).strip()}"
                extra["gutter_pt"] = spacing
                extra["gutters"] = (len(columns) + 1, 2)
            else:
                base = records[owner]["box"]
                dx = gaps * spacing
                dy = spacing if owner == "LG01" else 0
                box = Box(
                    base.x + x * cell + dx,
                    base.y + y * cell + dy,
                    w * cell,
                    h * cell,
                )
                pos_x = (
                    f"{x}{gap_label(gaps)}" if x or not dx else gap_label(gaps).strip()
                )
                pos_y = gap_label(1).strip() if dy else str(y)
                position = f"{owner} +({pos_x}, {pos_y})"
                if dx or dy:
                    extra["offset_pt"] = [dx, dy]
            sw = _extent(w, "C", nx, None)[1]
            sh = _extent(h, "R", ny, None)[1]
            spec = dict(kind=kind, parent=owner, x=x, y=y, w=sw, h=sh, **extra)
            records[cid] = dict(
                box=box,
                spec=spec,
                position=position,
                size=f"{sw} × {sh}",
                label=label,
                edge=edge,
                color=plan["appearance"]["colors"][cfg["color"]],
            )

        add(
            "LG01",
            cfg["kind"],
            cfg["label"],
            parent,
            (cfg["x"], cfg["y"]),
            (width, height),
            edge=cfg["tag_edge"],
            anchor=cfg["anchor"],
        )
        offset = 0
        for i, (w, h, title, items) in enumerate(columns, 1):
            group = f"GP{i:02d}"
            add(
                group,
                "LegendGroup",
                f"Group {i}",
                "LG01",
                (offset, 0),
                (w, h),
                gaps=i,
                edge="above",
            )
            offset += w
            y = 0
            if title:
                add(
                    f"GH{i:02d}",
                    "LegendGroupTitle",
                    "Heading",
                    group,
                    (0, 0),
                    (w, self.heading),
                    text=title,
                    settings=cfg["title_settings"],
                )
                y += self.heading
            for cid in items:
                index = cid[2:]
                add(
                    cid,
                    "LegendItem",
                    f"Entry {int(index)}",
                    group,
                    (0, y),
                    (w, self.row),
                    edge="left",
                )
                add(
                    "LS" + index,
                    "LegendSymbol",
                    "Symbol",
                    cid,
                    (0, 0),
                    (self.symbol, self.row),
                )
                add(
                    "LT" + index,
                    "LegendText",
                    "Text",
                    cid,
                    (self.symbol, 0),
                    (w - self.symbol, self.row),
                    settings=cfg["text_settings"],
                )
                y += self.row
        return records
