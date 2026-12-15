"""Compile publication recipes into normal Jarvis-PLOT frame and style bundles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
import re

from ...report.boxes import Box, contains, overlaps
from ...report.geometry import load_frame
from ...report.ratio_grid import _extent, _span

ROOT = Path(__file__).resolve().parents[2] / "cards"


def merge(base, patch):
    """Settings are inherited by field. Arrays, including tick positions, replace."""
    result = deepcopy(base)
    for key, value in patch.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(result.get(key), dict) and isinstance(value, dict)
            else deepcopy(value)
        )
    return result


def span(address, size, mark, count, frame):
    if not isinstance(address, str) or not re.fullmatch(
        rf"{mark}(0|[1-9]\d*)\.[0-{count}]", address
    ):
        raise ValueError(f"invalid {mark} address {address!r}")
    if not isinstance(size, str) or not re.fullmatch(
        rf"(0|[1-9]\d*){mark}[0-{count - 1}](?:\+G)?", size
    ):
        raise ValueError(f"invalid {mark} span {size!r}")
    steps, normalized = _extent(size, mark, count, int(address.split(".")[1]))
    if steps < 1 or normalized != size:
        raise ValueError(f"{size} is not a valid span at {address}")
    return _span(address, steps, count, frame.cell, frame.gutter)


class AbstractComponent(ABC):
    """An allocated component supplies native axes arguments and frame settings."""

    binding: str
    fields: frozenset[str] = frozenset()

    def __init__(self, cid, spec, library, frame):
        self.cid, self.spec, self.library = cid, spec, library
        self.name = spec["axis"]
        if not re.fullmatch(self.binding, self.name):
            raise ValueError(f"invalid {spec['kind']} binding {self.name}")
        extra = (
            set(spec) - {"axis", "kind", "x", "y", "w", "h", "settings"} - self.fields
        )
        if extra:
            raise ValueError(f"unknown fields {sorted(extra)}")
        x, w = span(spec["x"], spec["w"], "C", int(frame.module_w / frame.cell), frame)
        y, h = span(spec["y"], spec["h"], "R", int(frame.module_h / frame.cell), frame)
        self.allocation = self.box = Box(x, y, w, h)

    @abstractmethod
    def configure(self):
        """Return axes kwargs and component defaults for the existing YAML merger."""

    def install(self, output, canvas):
        kwargs, defaults = self.configure()
        b = self.box
        kwargs["rect"] = [
            b.x / canvas.w,
            1 - b.bottom / canvas.h,
            b.w / canvas.w,
            b.h / canvas.h,
        ]
        output["axes"][self.name] = kwargs
        output[self.name] = merge(defaults, self.spec.get("settings", {}))


class PanelComponent(AbstractComponent):
    binding = "ax(?:[lbr]|[0-9]+)?"
    fields = frozenset(
        {"share_x", "share_y", "sides", "grid", "references", "annotations"}
    )

    def configure(self):
        settings = deepcopy(self.library["panel"])
        settings["sides"] = merge(self.library["sides"], self.spec.get("sides", {}))
        settings["guides"] = merge(self.library["grid"], self.spec.get("grid", {}))
        settings["references"] = self.spec.get("references", [])
        settings["annotations"] = self.spec.get("annotations", [])
        return {}, settings


class BrandComponent(AbstractComponent):
    binding = "axlogo"

    def configure(self):
        if self.box.w != self.box.h:
            raise ValueError("the icon must be square")
        return dict(frameon=False, xticks=[], yticks=[]), {}


class ColorbarComponent(AbstractComponent):
    binding = "axc[0-9]*"

    def configure(self):
        return {}, self.library["colorbar"]


class TriangleComponent(AbstractComponent):
    binding = "axtri"

    def configure(self):
        b = self.box
        side = min(b.w, 2 * b.h / math.sqrt(3))
        height = side * math.sqrt(3) / 2
        self.box = Box(b.x + (b.w - side) / 2, b.y + (b.h - height) / 2, side, height)
        return dict(
            frameon=False, xticks=[], yticks=[], xlim=[0, 1], ylim=[0, 1]
        ), self.library["triangle"]


REGISTRY = {
    "panel": PanelComponent,
    "triangle": TriangleComponent,
    "brand": BrandComponent,
    "colorbar": ColorbarComponent,
}


def compile_card(card, library=None):
    """Compile only the selected recipe. Malformed publication settings stay isolated."""
    if library is None:
        library = json.loads(
            (ROOT / "publication/components.json").read_text(encoding="utf-8")
        )
    recipe = card["Publication"]
    grid, _ = load_frame(ROOT / "report/a4-frame.json")
    width = grid.column_width(library["figure"]["columns"])
    height = grid.figure_height(
        recipe.get("rows", library["figure"]["rows"]) * int(grid.module_h / grid.cell)
    )
    canvas = Box(0, 0, width, height)
    frame = {"axes": {}, "figure": {"figsize": [width / 72, height / 72]}}
    components = {}
    specs = recipe["components"]
    if not specs or "IC01" in specs:
        raise ValueError(
            "publication requires panel components and reserves IC01 for the brand"
        )
    for cid, spec in {**specs, "IC01": library["brand"]}.items():
        try:
            if not re.fullmatch(r"[A-Z]+[0-9]+", cid):
                raise ValueError("invalid component ID")
            component = REGISTRY[spec["kind"]](cid, spec, library, grid)
            if component.name in components:
                raise ValueError(f"duplicate axis {component.name}")
            if not contains(canvas, component.box):
                raise ValueError("allocation exceeds the canvas")
            component.install(frame, canvas)
            components[component.name] = component
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Publication.components.{cid}: {exc}") from exc
    for a, b in combinations(components.values(), 2):
        if overlaps(a.allocation, b.allocation):
            raise ValueError(f"Publication: {a.cid} overlaps {b.cid}")
    for component in components.values():
        for dim in ("x", "y"):
            ref = component.spec.get("share_" + dim)
            if not ref:
                continue
            other = components.get(ref)

            def bounds(box):
                return (box.x, box.w) if dim == "x" else (box.y, box.h)

            if (
                not isinstance(component, PanelComponent)
                or not isinstance(other, PanelComponent)
                or other is component
                or bounds(component.box) != bounds(other.box)
            ):
                raise ValueError(
                    f"{component.cid} must align with shared {dim} axis {ref}"
                )
            visited = {component.name}
            while ref:
                if ref in visited:
                    raise ValueError(f"cyclic shared {dim} axis at {ref}")
                visited.add(ref)
                ref = (
                    components[ref].spec.get("share_" + dim)
                    if ref in components
                    else None
                )
    layout = {
        "width": width,
        "height": height,
        "bands": library["bands"],
        "anchors": deepcopy(library["anchors"]),
        "guides": library["guides"],
        "grid": [grid.module_w, grid.module_h, grid.cell, grid.gutter],
        "axes": {name: {"cid": c.cid, **c.spec} for name, c in components.items()},
    }
    for name, entry in layout["axes"].items():
        entry["rect"] = list(frame["axes"][name]["rect"])
    if "horizontal" in recipe:
        alternative = deepcopy(card)
        alt = alternative["Publication"]
        for cid, patch in alt.pop("horizontal").items():
            if cid not in alt["components"] or set(patch) - {"x", "y", "w", "h"}:
                raise ValueError(
                    f"Publication.horizontal.{cid}: expected an existing allocation and grid fields"
                )
            alt["components"][cid].update(patch)
        layout["horizontal_axes"] = compile_card(alternative, library)["Geometry"][
            "publication"
        ]["axes"]
    return {**card, "Geometry": {"publication": layout}, "Frame": frame}


def select_layout(plan, frame):
    """Choose one geometry for the axes, Design overlay and Report dimension table."""
    for name, spec in plan["axes"].items():
        if spec["kind"] != "colorbar":
            continue
        orientation = frame[name]["orientation"]
        if orientation not in ("horizontal", "vertical"):
            raise ValueError(f"{name}: unknown colorbar orientation")
        if orientation == "horizontal":
            if "horizontal_axes" not in plan:
                raise ValueError(f"{name}: provide a horizontal allocation")
            return plan["horizontal_axes"]
    return plan["axes"]
