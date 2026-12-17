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
from .geometry import merge, resolve_components
from .legend import LegendComponent
from .ticks import TickComponent
from .triangle import EDGE_KINDS, resolve_edges

ROOT = Path(__file__).resolve().parents[2] / "cards"


def span(address, size, mark, count, frame):
    if not isinstance(address, str) or not re.fullmatch(
        rf"{mark}(0|[1-9]\d*)\.[0-{count}]", address
    ):
        raise ValueError(f"invalid {mark} address {address!r}")
    if not isinstance(size, str) or not re.fullmatch(
        rf"(0|[1-9]\d*){mark}[0-{count - 1}]G?", size
    ):
        raise ValueError(f"invalid {mark} span {size!r}")
    steps, normalized = _extent(size, mark, count, int(address.split(".")[1]))
    if steps < 1 or normalized != size:
        raise ValueError(f"{size} is not a valid span at {address}")
    return _span(address, steps, count, frame.cell, frame.gutter)


def _envelope(start, length, module, cell, gap, mark):
    """Cover a measured interval with whole cells and gutters, without moving ink."""
    cells = round(module / cell)
    pitch = module + gap

    def boundary(value, rounding):
        block, local = divmod(round(value, 6), pitch)
        offset = min(rounding(local / cell), cells + 1)
        return int(block) * (cells + 1) + offset

    first = boundary(start, math.floor)
    last = boundary(start + length, math.ceil)
    block, phase = divmod(first, cells + 1)
    _, size = _extent(last - first, mark, cells, phase)
    return f"{mark}{block}.{phase}", size


def component_slot(record, records, grid):
    """Resolve one shared grid allocation for the overlay and dimension table."""
    mw, mh, cell, gap = grid
    x, y, w, h = record["box"]
    parent = record.get("parent")
    px, py = records[parent]["box"][:2] if parent else (0, 0)
    if "allocation" not in record:
        col, width = _envelope(x - px, w, mw, cell, gap, "C")
        row, height = _envelope(y - py, h, mh, cell, gap, "R")
        record["allocation"] = [col, row, width, height]

    def physical(address, extent, module):
        count = round(module / cell)
        phase = int(address.split(".")[1])
        steps, _ = _extent(extent, address[0], count, phase)
        return _span(address, steps, count, cell, gap)

    col, row, width, height = record["allocation"]
    left, width_pt = physical(col, width, mw)
    top, height_pt = physical(row, height, mh)
    return left + px, top + py, width_pt, height_pt


class AbstractComponent(ABC):
    """An allocated component supplies native axes arguments and frame settings."""

    binding: str
    fields: frozenset[str] = frozenset()

    def __init__(self, cid, spec, library, frame, allocation=None):
        self.cid, self.spec, self.library = cid, spec, library
        self.name = spec["axis"]
        if not re.fullmatch(self.binding, self.name):
            raise ValueError(f"invalid {spec['kind']} binding {self.name}")
        extra = (
            set(spec) - {"axis", "kind", "x", "y", "w", "h", "settings"} - self.fields
        )
        if extra:
            raise ValueError(f"unknown fields {sorted(extra)}")
        if allocation is not None:
            self.allocation = self.box = allocation
            return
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
    fields = frozenset({"side"})

    def __init__(self, cid, spec, library, frame, allocation=None):
        super().__init__(cid, spec, library, frame, allocation)
        # A local side starts at the vertex, independently of page gutter phase.
        self.side = None
        if "side" in spec:
            _, self.side = span(
                "C0.0", spec["side"], "C", int(frame.module_w / frame.cell), frame
            )

    def configure(self):
        b = self.box
        side = min(b.w, 2 * b.h / math.sqrt(3))
        if self.side is not None:
            if self.side > side + 1e-6:
                raise ValueError("triangle side exceeds its allocation")
            side = self.side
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


def _declared_components(recipe, library, grid):
    """Use only declared CIDs, in card order. Defaults come from components.json."""
    declared = recipe.get("components")
    if not isinstance(declared, dict) or not declared or "FG01" not in declared:
        raise ValueError("Publication.components must declare the FG01 canvas")
    defaults = library["components"]
    if "layout" in recipe:
        # Grouped layouts use the same CID for different types of axes.
        defaults = {"FG01": defaults["FG01"]}
        for name in recipe["layout"]:
            group = library["groups"][name]
            if defaults.keys() & group.keys():
                raise ValueError(f"Duplicate component in layout group {name}")
            defaults.update(group)
    unknown = declared.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown publication components: {sorted(unknown)}")
    nodes = {}
    for cid, fields in declared.items():
        if not isinstance(fields, dict):
            raise ValueError(f"Publication.components.{cid} must be an object")
        invalid = fields.keys() & {"extends", "inherit", "component_overrides"}
        if invalid:
            raise ValueError(
                f"Publication.components.{cid}: unsupported {sorted(invalid)}"
            )
        node = merge(defaults[cid], fields)
        if "kind" in defaults[cid] and node["kind"] != defaults[cid]["kind"]:
            raise ValueError(f"{cid}: invalid component kind")
        if node.get("parent") is not None and node["parent"] not in declared:
            raise ValueError(f"{cid}: missing parent {node['parent']}")
        nodes[cid] = node

    edges = {
        cid: nodes.pop(cid)
        for cid in list(nodes)
        if nodes[cid].get("kind") in EDGE_KINDS
    }
    ticks = {}
    legends = {}
    for cid, node in list(nodes.items()):
        if node.get("fill_parent"):
            parent = nodes[node["parent"]]
            for key, value in (
                ("x", 0),
                ("y", 0),
                ("w", parent["w"]),
                ("h", parent["h"]),
            ):
                if key not in declared[cid]:
                    node[key] = value
        if node.get("kind") == "InsetLegend":
            parent = nodes.get(node["parent"])
            if cid != "LG01" or not parent or parent["kind"] != "panel":
                raise ValueError(f"{cid}: expected LG01 attached to a panel")
            legends[parent["axis"]] = LegendComponent.from_card(
                nodes.pop(cid), library, grid
            )
            continue
        if node.get("kind") == "Ticks":
            parent = nodes.get(node["parent"])
            if not parent or parent["kind"] not in ("panel", "colorbar"):
                raise ValueError(f"{cid}: ticks require a panel or colorbar parent")
            axis = ticks.setdefault(parent["axis"], {})
            if node["side"] in axis:
                raise ValueError(f"{cid}: duplicate {node['side']} tick component")
            axis[node["side"]] = TickComponent.from_card(cid, nodes.pop(cid), library)
            continue
        if node["parent"] in (None, "FG01"):
            span(node["x"], node["w"], "C", int(grid.module_w / grid.cell), grid)
            span(node["y"], node["h"], "R", int(grid.module_h / grid.cell), grid)
        elif any(type(node[key]) is not int or node[key] < 0 for key in ("x", "y")):
            raise ValueError(f"{cid}: expected non-negative grid offsets")
    sizes = (grid.module_w, grid.module_h, grid.cell, grid.gutter)
    resolved = resolve_components(nodes, sizes, library["appearance"])
    root = resolved["FG01"]["box"]
    if root.x or root.y:
        raise ValueError("FG01 must start at the canvas origin")
    specs = {
        cid: {
            key: value
            for key, value in node.items()
            if key not in ("parent", "label", "color", "tag_edge")
        }
        for cid, node in nodes.items()
        if node.get("kind") in REGISTRY
    }
    return root, specs, resolved, ticks, legends, edges, tuple(declared)


def select_card(variant, card, orientation):
    """Select exactly one standalone card for the requested YAML orientation."""
    if orientation == "horizontal" and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", variant):
        path = ROOT / "publication" / f"{variant}Horizontal.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return card


def compile_card(card, library=None):
    """Compile one self-contained publication card against the component library."""
    recipe = card["Publication"]
    for node, path in ((card, "card"), (recipe, "Publication")):
        invalid = node.keys() & {
            "extends",
            "inherit",
            "component_overrides",
            "component_set",
            "horizontal_card",
        }
        if invalid:
            raise ValueError(
                f"{path}: unsupported {sorted(invalid)}. Declare CIDs in Publication.components"
            )
    unknown = recipe.keys() - {"components", "layout"}
    if unknown:
        raise ValueError(f"Unknown Publication fields: {sorted(unknown)}")
    if library is None:
        library = json.loads(
            (ROOT / "publication/components.json").read_text(encoding="utf-8")
        )
    grid, _ = load_frame(ROOT / "report/a4-frame.json")
    canvas, specs, resolved, ticks, legends, edges, order = _declared_components(
        recipe, library, grid
    )
    width, height = canvas.w, canvas.h
    frame = {"axes": {}, "figure": {"figsize": [width / 72, height / 72]}}
    components = {}
    if not specs or "IC01" in specs:
        raise ValueError(
            "publication requires panel components and reserves IC01 for the brand"
        )
    if "IC01" in resolved:
        brand = merge(
            library["brand"], {"settings": resolved["IC01"]["spec"].get("settings", {})}
        )
        for key in ("x", "y", "w", "h"):
            brand[key] = resolved["IC01"]["spec"][key]
        credit = resolved.get("CR01", {}).get("spec", {}).get("settings", {})
        if "CR01" not in resolved:
            brand["settings"]["text"] = []
        for index, line in enumerate(credit.get("lines", [])):
            if index >= len(brand["settings"]["text"]):
                raise ValueError(f"CR01: missing text for line {index + 1}")
            if line.get("ink_align") not in (None, "top", "bottom"):
                raise ValueError("CR01: ink_align must be top or bottom")
            brand["settings"]["text"][index].update(
                {k: v for k, v in line.items() if k != "ink_align"}
            )
        specs["IC01"] = brand
    for cid, spec in specs.items():
        try:
            if not re.fullmatch(r"[A-Z]+[0-9]+", cid):
                raise ValueError("invalid component ID")
            component = REGISTRY[spec["kind"]](
                cid, spec, library, grid, resolved[cid]["box"]
            )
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
        "layout_groups": recipe.get("layout", []),
        "anchors": deepcopy(library["anchors"]),
        "guides": library["guides"],
        "grid": [grid.module_w, grid.module_h, grid.cell, grid.gutter],
        "axes": {name: {"cid": c.cid, **c.spec} for name, c in components.items()},
    }
    layout["appearance"] = library["appearance"]
    layout["components"] = resolved
    if edges:
        if "axtri" not in components:
            raise ValueError("Triangle edges require axtri")
        resolve_edges(layout, edges, components["axtri"].box)
    if "layout" not in recipe:
        layout["legend_components"] = legends
        layout["tick_components"] = ticks
        for name, sides in ticks.items():
            panel = layout["axes"][name]
            for side, tick in sides.items():
                local = panel.get("sides", {}).get(side, {})
                if panel["kind"] == "colorbar":
                    settings = tick.configure(library["sides"][side], local)
                    tick.configure_colorbar(frame[name], settings)
                else:
                    settings = tick.configure(frame[name]["sides"][side], local)
                    frame[name]["sides"][side] = settings
                resolved[tick.cid] = tick.resolve(layout, settings)
        # Keep the reference table in card order, including zero-depth edges.
        layout["components"] = {cid: resolved[cid] for cid in order if cid in resolved}
    for name, entry in layout["axes"].items():
        entry["rect"] = list(frame["axes"][name]["rect"])
    return {**card, "Geometry": {"publication": layout}, "Frame": frame}


def select_layout(plan, frame):
    """Choose one geometry for the axes, Design overlay and Report dimension table."""
    for name, spec in plan["axes"].items():
        if spec["kind"] != "colorbar":
            continue
        orientation = frame[name]["orientation"]
        if orientation not in ("horizontal", "vertical"):
            raise ValueError(f"{name}: unknown colorbar orientation")
        if orientation != spec.get("settings", {}).get("orientation", "vertical"):
            raise ValueError(f"{name}: provide a {orientation} allocation")
    return plan["axes"]
