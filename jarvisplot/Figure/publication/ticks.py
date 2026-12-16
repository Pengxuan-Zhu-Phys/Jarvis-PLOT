"""One selectable tick component per panel edge. Only exterior space is reserved."""

from dataclasses import dataclass

from ...report.boxes import Box
from ...report.ratio_grid import _extent
from .geometry import merge


@dataclass(frozen=True)
class TickComponent:
    cid: str
    node: dict
    horizontal: bool

    @classmethod
    def from_card(cls, cid, node, library):
        name = node["component"]
        preset = library["tick_components"].get(name)
        if preset is None:
            raise ValueError(f"{cid}: unknown tick component {name!r}")
        side = node["side"]
        horizontal = side in ("bottom", "top")
        axis = "x" if horizontal else "y"
        if side not in ("bottom", "top", "left", "right") or preset["axis"] != axis:
            raise ValueError(f"{cid}: {name} cannot attach to {side}")
        defaults = library["tick_defaults"][axis]
        spec = merge(merge(defaults, preset), node)
        for key in ("mark_units", "label_units"):
            if type(spec[key]) is not int or spec[key] < 1:
                raise ValueError(f"{cid}: {key} must be a positive integer")
        if "x" in node or "y" in node or ("w" if horizontal else "h") in node:
            raise ValueError(f"{cid}: position and length follow the {side} edge")
        return cls(cid, spec, horizontal)

    def configure(self, base, local):
        """Keep frame, major and minor styling independent of the selected preset."""
        direction = self.node["direction"]
        if direction not in ("in", "out", "inout", "none"):
            raise ValueError(f"{self.cid}: invalid tick direction {direction!r}")
        selected = {}
        for level in ("major", "minor"):
            marks = {"visible": direction != "none"}
            if direction != "none":
                marks["direction"] = direction
            selected[level] = merge(marks, self.node.get(level, {}))
        for key in ("labels", "minor_labels"):
            labels = dict(self.node.get(key, {}))
            if "fontsize" in labels:
                labels["size"] = labels.pop("fontsize")
            labels.setdefault("visible", key == "labels" and self.node["numbers"])
            selected[key] = labels
        return merge(merge(base, selected), local)

    def configure_colorbar(self, frame, settings):
        """Keep the native color scale and locator while applying the tick preset."""
        side = self.node["side"]
        ticks = frame["ticks"]
        ticks["ticks_position"] = side
        ticks["both"].update(
            labelsize=settings["labels"]["size"],
            pad=settings["labels"]["pad"],
            direction=settings["major"]["direction"],
        )
        for level in ("major", "minor"):
            marks = settings[level]
            ticks[level].update(
                length=marks["length"] if marks["visible"] else 0,
                width=marks["stroke"],
            )

    def resolve(self, plan, settings):
        """Resolve after YAML overrides, so a changed direction also moves the labels."""
        side = self.node["side"]
        parent = plan["components"][self.node["parent"]]
        panel = parent["box"]
        mw, mh, cell, gap = plan["grid"]
        directions = {
            settings[k]["direction"]
            for k in ("major", "minor")
            if settings[k]["visible"]
        }
        outward = bool(directions & {"out", "inout"})
        numbers = settings["labels"]["visible"] or settings["minor_labels"]["visible"]
        marks = self.node["mark_units"] if outward else 0
        text = self.node["label_units"] if numbers else 0
        cross = "h" if self.horizontal else "w"
        units = self.node.get(cross, marks + text)
        if type(units) is not int or units < marks + int(numbers):
            raise ValueError(f"{self.cid}: invalid {cross} in 5 pt units")
        depth = units * cell
        if self.horizontal:
            box = Box(
                panel.x,
                panel.bottom if side == "bottom" else panel.y - depth,
                panel.w,
                depth,
            )
            width = parent["spec"]["w"]
            height = _extent(units, "R", int(mh / cell), None)[1]
        else:
            box = Box(
                panel.right if side == "right" else panel.x - depth,
                panel.y,
                depth,
                panel.h,
            )
            width = _extent(units, "C", int(mw / cell), None)[1]
            height = parent["spec"]["h"]

        def address(pt, mark, module):
            block, offset = divmod(pt, module + gap)
            if offset % cell:
                return None
            return f"{mark}{int(block)}.{int(offset / cell)}"

        x, y = address(box.x, "C", mw), address(box.y, "R", mh)
        position = f"{x}  {y}" if x and y else f"{self.node['parent']} / {side}"
        # Offsets are in physical points. Number ink can extend past either end.
        label = self.node["label"]
        expected = (
            set() if self.node["direction"] == "none" else {self.node["direction"]}
        )
        if directions != expected or self.node["numbers"] != numbers:
            # YAML can override just one tick level. Report the effective mode.
            axis = "X" if self.horizontal else "Y"
            mode = "mixed" if len(directions) > 1 else next(iter(directions), "none")
            if mode == "none":
                mode = "labels" if numbers else "off"
            elif not numbers:
                mode = "dual only" if mode in ("mixed", "inout") else mode + " only"
            label = f"{axis} {mode}"
        return dict(
            box=box,
            spec={**self.node, "x": x, "y": y, "w": width, "h": height},
            position=position,
            size=f"{width} × {height}",
            label=label,
            edge="inside",
            color=plan["appearance"]["colors"][self.node["color"]],
            label_start=marks * cell,
        )
