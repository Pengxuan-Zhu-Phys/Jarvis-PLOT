"""Resolve component geometry in physical points once per publication card."""

from copy import deepcopy

from ...report.boxes import contains
from ...report.ratio_grid import resolve_slots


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


def resolve_components(spec, grid, appearance):
    def require(ok, cid, reason):
        if not ok:
            raise ValueError(f"Component layout: {cid} {reason}")

    slots, sizes = resolve_slots(spec, grid, require)
    result = {}
    for cid, node in spec.items():
        parent = node["parent"]
        x, y = node["x"], node["y"]
        if parent:
            require(contains(slots[parent], slots[cid]), cid, f"exceeds {parent}")
        position = f"{x}  {y}" if parent in (None, "FG01") else f"{parent} +({x}, {y})"
        result[cid] = dict(
            box=slots[cid],
            spec=node,
            position=position,
            size=sizes[cid],
            label=node["label"],
            edge=node.get("tag_edge", "above" if "axis" in node else "inside"),
            color=appearance["colors"][node["color"]],
        )
    return result
