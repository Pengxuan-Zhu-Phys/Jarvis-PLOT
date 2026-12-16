"""Publication-specific decorations on real Matplotlib axes."""

from __future__ import annotations

from itertools import combinations
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg

from .axes import decorate_panel, prepare_panel_axes, validate_bands
from .cards import merge, select_layout
from .guides import design as design


def prepare(fig, overrides):
    plan = fig._geometry["publication"]
    fig._publication_overrides = overrides
    size = fig.frame["figure"]["figsize"]
    if not np.allclose(
        np.array(size) * 72, [plan["width"], plan["height"]], atol=1e-6, rtol=0
    ):
        raise ValueError("frame.figure.figsize conflicts with the publication grid")
    if set(fig.frame["axes"]) - set(plan["axes"]):
        raise ValueError("Declare additional axes on the publication card")
    plan["axes"] = select_layout(plan, fig.frame)
    for name, spec in plan["axes"].items():
        geometry = fig.frame["axes"][name]
        if "rect" in overrides.get("axes", {}).get(name, {}):
            original = spec["rect"]
            if not np.allclose(geometry["rect"], original, rtol=0, atol=1e-6):
                raise ValueError(f"frame.axes.{name}.rect conflicts with {spec['cid']}")
        geometry["rect"] = list(spec["rect"])
        if spec["kind"] == "panel":
            labels = fig.frame[name]["labels"]
            for dim in ("x", "y"):
                # A shared title on the main panel supersedes the outer card default.
                source = spec.get("share_" + dim)
                if (
                    source
                    and dim in overrides.get(source, {}).get("labels", {})
                    and dim not in overrides.get(name, {}).get("labels", {})
                ):
                    labels.pop(dim, None)
                unit = labels.get(dim + "unit")
                if unit:
                    labels[dim] = f"{labels.get(dim, '')} [{unit}]".strip()
        if spec["kind"] != "colorbar":
            continue
        cfg = fig.frame[name]
        horizontal = cfg["orientation"] == "horizontal"
        if horizontal:
            plan["anchors"]["bottom"] = plan["anchors"]["horizontal_bottom"]
        cfg["ticks"].setdefault("ticks_position", "bottom" if horizontal else "right")
        cfg["isxlabel"] = horizontal
        key = "xlabel" if horizontal else "ylabel"
        label = cfg["label"]
        other = "ylabel" if horizontal else "xlabel"
        if other in label:
            label.setdefault(key, label.pop(other))
        if cfg.get("units"):
            label[key] = f"{label.get(key, '')} [{cfg['units']}]".strip()
        if cfg.get("extend") not in ("neither", "both", "min", "max"):
            raise ValueError(f"{name}: invalid colorbar extension")


def triangle(fig, ax):
    """The equilateral data transform is exact. Tick displacements use unit normals."""
    cfg = fig.frame["axtri"]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    bounds = ax.get_position()
    width, height = (
        bounds.width * fig.fig.get_figwidth() * 72,
        bounds.height * fig.fig.get_figheight() * 72,
    )
    scale = np.array([width, height])
    vertices = np.array([[0, 0], [1, 0], [0.5, 1.0]])
    cid = fig._geometry["publication"]["axes"]["axtri"]["cid"]
    for i, name in enumerate(("bottom", "right", "left")):
        a, b, c = vertices[[i, (i + 1) % 3, (i + 2) % 3]]
        vector = (b - a) * scale
        normal = np.array([vector[1], -vector[0]]) / np.linalg.norm(vector) / scale
        edge = cfg.get("sides", {}).get(name, {})
        frame = merge(cfg["frame"], edge.get("frame", {}))
        ax.plot(
            *np.array([a, b]).T,
            **frame,
            gid=f"{cid}.{name}.frame",
            zorder=20,
            clip_on=False,
        )
        grid = cfg["grid"]
        if not 0.001 <= grid["sep"] <= 1:
            raise ValueError("axtri.grid.sep must be in [0.001,1]")
        for t in np.arange(grid["sep"], 1, grid["sep"]):
            start = a + t * (b - a)
            ax.plot(
                *np.array([start, start + (c - a) * (1 - t)]).T,
                **grid["style"],
                gid=f"{cid}.{name}.grid",
                zorder=0,
            )
        ticks = merge(cfg["ticks"], edge.get("ticks", {}))
        angle = (0, -60, 60)[i]
        for level in ("major", "minor"):
            step = ticks[level + "sep"]
            if not 0.001 <= step <= 1:
                raise ValueError(f"Invalid {name} {level} step")
            for t in np.arange(step, 1 - 1e-8, step):
                if level == "minor" and np.isclose(
                    t / ticks["majorsep"], round(t / ticks["majorsep"])
                ):
                    continue
                v = a + t * (b - a)
                length = ticks[level + "length"]
                d0, d1 = {
                    "in": (-length, 0),
                    "out": (0, length),
                    "inout": (-length / 2, length / 2),
                }[ticks["direction"]]
                ax.plot(
                    *np.array([v + normal * d0, v + normal * d1]).T,
                    color=frame["color"],
                    linewidth=ticks["stroke"],
                    zorder=21,
                    gid=f"{cid}.{name}.{level}",
                    clip_on=False,
                )
                if level == "major":
                    ax.text(
                        *(v + normal * (ticks["pad"] + d1)),
                        f"{t:.0%}",
                        gid=f"{cid}.{name}.labels",
                        fontsize=ticks["size"],
                        ha="center",
                        va="center",
                        rotation=angle,
                        color=frame["color"],
                    )
        title = cfg["title"]
        ax.text(
            *((a + b) / 2 + normal * title["pad"]),
            cfg["labels"][name],
            gid=f"{cid}.{name}.title",
            fontsize=title["size"],
            ha="center",
            va="center",
            rotation=angle,
            color=frame["color"],
            weight="bold",
        )
    for i, text in enumerate(cfg.get("vertices", [])):
        v = vertices[i]
        ax.annotate(
            text,
            v,
            xytext=((v[0] - 0.5) * 18, 10 if i == 2 else -7),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )


def validate_ink(fig, renderer):
    """Measure visible labels and explicit legend placement before any output is opened."""
    from shapely.geometry import box as rectangle
    from shapely.affinity import rotate

    boxes = []
    for name, adapter in fig.axes.items():
        ax = getattr(adapter, "ax", adapter)
        labels = [*ax.texts, ax.xaxis.label, ax.yaxis.label]
        if name.startswith("axc"):
            labels.extend([*ax.get_xticklabels(), *ax.get_yticklabels()])
        for text in labels:
            if not text.get_visible() or not text.get_text():
                continue
            box = text.get_window_extent(renderer)
            if box.width and box.height:
                ink = rectangle(*box.extents)
                angle = text.get_rotation()
                if angle and text.get_ha() == "center" and text.get_va() == "center":
                    try:
                        text.set_rotation(0)
                        raw = text.get_window_extent(renderer)
                        ink = rotate(rectangle(*raw.extents), angle)
                    finally:
                        text.set_rotation(angle)
                boxes.append((f"{name}.{text.get_gid() or text.get_text()}", ink))
        legend = ax.get_legend()
        if legend and legend.get_visible():
            box = legend.get_window_extent(renderer)
            boxes.append((f"{name}.legend", rectangle(*box.extents)))
            # Inspect the actual data paths in display coordinates. Lines belonging
            # to frame ticks use their own GID and are excluded.
            for line in ax.lines:
                if (
                    not line.get_visible()
                    or line.get_gid()
                    or line.get_transform() != ax.transData
                ):
                    continue
                if (
                    line.get_path()
                    .transformed(line.get_transform())
                    .intersects_bbox(box, filled=False)
                ):
                    raise ValueError(f"{name}.legend overlaps a data line")
            for col in ax.collections:
                if not col.get_visible():
                    continue
                from matplotlib.collections import (
                    PathCollection,
                    LineCollection,
                    PolyCollection,
                )

                if isinstance(col, PathCollection):
                    points = col.get_offset_transform().transform(col.get_offsets())
                    if any(box.contains(*point) for point in points):
                        raise ValueError(f"{name}.legend overlaps a data marker")
                elif isinstance(col, (LineCollection, PolyCollection)):
                    for path in col.get_paths():
                        if path.transformed(col.get_transform()).intersects_bbox(
                            box, filled=isinstance(col, PolyCollection)
                        ):
                            raise ValueError(
                                f"{name}.legend overlaps a data collection"
                            )
    for cid, box in boxes:
        if not rectangle(*fig.fig.bbox.extents).covers(box):
            raise ValueError(f"{cid} extends outside the publication canvas")
    for (a, u), (b, v) in combinations(boxes, 2):
        if u.intersection(v).area > 1e-6:
            raise ValueError(f"publication ink collision: {a} and {b}")


def decorate(fig):
    plan = fig._geometry["publication"]
    fig._publication_edges = {}
    sides = prepare_panel_axes(fig, plan)
    for name, entry in plan["axes"].items():
        if name not in fig.axes:
            continue
        if "tick_components" in plan and entry["kind"] in ("panel", "colorbar"):
            from .placement import place_axis_components

            place_axis_components(fig, name, plan)
        if entry["kind"] == "panel":
            decorate_panel(fig, name, plan, sides[name])


def validate(fig):
    plan = fig._geometry["publication"]
    if "tick_components" in plan and "CR01" in plan["components"]:
        from .placement import place_brand

        place_brand(fig, plan["components"])
    renderer = RendererAgg(1, 1, fig.fig.dpi)
    fig.fig.draw(renderer)
    validate_bands(fig, renderer)
    validate_ink(fig, renderer)
