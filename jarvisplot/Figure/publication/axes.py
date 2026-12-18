"""Render edge-local ticks using the native axis locators and data transforms."""

from __future__ import annotations

from itertools import combinations
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D, ScaledTranslation
from ..layout_runtime import tick_label_props
from matplotlib.ticker import MaxNLocator

from ...report.axis_sides import TickLevel


def _configure_locator(ax, dim, tick_cfg, plan):
    """Finalize the native locator once, on the owner of the shared dimension."""
    axis = getattr(ax, dim + "axis")
    if "positions" not in tick_cfg and axis.get_scale() == "linear":
        length = "width" if dim == "x" else "height"
        limit = getattr(ax.get_position(), length) * plan[length]
        axis.set_major_locator(
            MaxNLocator(
                nbins=max(2, min(5, int(limit / (33 if dim == "x" else 23)))),
                steps=[1, 2, 2.5, 5, 10],
                prune=tick_cfg.get("prune"),
            )
        )


def _tick_data(config, dim):
    cfg = config.get("ticks", {}).get(dim, {})
    values = {
        "positions": cfg.get("positions", cfg.get("pos")),
        "labels": cfg.get("labels", cfg.get("labs")),
        "format": cfg.get("format"),
        "prune": cfg.get("prune"),
    }
    return {key: value for key, value in values.items() if value is not None}


def _check_tick_values(source, local, path, ref):
    for key, value in local.items():
        if not np.array_equal(source.get(key), value):
            raise ValueError(f"{path}.{key} conflicts with shared axis {ref}")


def _share_axis(fig, name, ref, dim, edges, sides):
    parent, ax = fig.axes[ref].ax, fig.axes[name].ax
    for attr in ("scale", "lim"):
        key = dim + attr
        target = getattr(parent, "get_" + key)()
        actual = getattr(ax, "get_" + key)()
        if key in fig.frame[name] and not np.array_equal(target, actual):
            raise ValueError(f"frame.{name}.{key} conflicts with shared axis {ref}")
        if attr == "scale" and target != actual:
            getattr(ax, "set_" + key)(target)

    _check_tick_values(
        _tick_data(fig.frame[ref], dim),
        _tick_data(fig.frame[name], dim),
        f"frame.{name}.ticks.{dim}",
        ref,
    )
    # Only the data fields of a custom edge travel with the shared dimension.
    for side in edges:
        for part, keys in (
            ("major", ("positions",)),
            ("minor", ("positions",)),
            ("labels", ("text", "format")),
            ("minor_labels", ("text", "format")),
        ):
            source = sides[ref][side][part]
            local = sides[name][side][part]
            _check_tick_values(
                source,
                {key: local[key] for key in keys if key in local},
                f"frame.{name}.sides.{side}.{part}",
                ref,
            )
            local.update({key: source[key] for key in keys if key in source})

    # Matplotlib shares locators and formatters while keeping artists local.
    getattr(ax, "share" + dim)(parent)


def prepare_panel_axes(fig, plan):
    """Share native tickers and edge-specific values, keeping all artists local."""
    sides = {}
    for name, panel in plan["axes"].items():
        if panel["kind"] != "panel" or name not in fig.axes:
            continue
        node = fig.frame[name]
        if set(node["sides"]) != {"top", "bottom", "left", "right"}:
            raise ValueError(f"{name}: expected top, bottom, left and right sides")
        overrides = fig._publication_overrides.get(name, {})
        sides[name] = {
            side: style_side(side, node, overrides) for side in node["sides"]
        }

    owners = {}

    def bind(name, dim, edges):
        if (name, dim) in owners:
            return owners[name, dim]
        ref = plan["axes"][name].get("share_" + dim)
        if ref:
            owner = bind(ref, dim, edges)
            _share_axis(fig, name, owner, dim, edges, sides)
        else:
            owner = name
            _configure_locator(
                fig.axes[name].ax, dim, _tick_data(fig.frame[name], dim), plan
            )
        owners[name, dim] = owner
        return owner

    for name in sides:
        bind(name, "x", ("bottom", "top"))
        bind(name, "y", ("left", "right"))
    return sides


def style_side(side, config, overrides):
    """Legacy explicit tick_params fields override publication defaults."""
    from .cards import merge

    result = merge(config["sides"][side], {})
    ticks = overrides.get("ticks", {})
    dim = "x" if side in ("top", "bottom") else "y"
    axis_ticks = config.get("ticks", {}).get(dim, {})
    if "format" in axis_ticks:
        result["labels"].setdefault("format", axis_ticks["format"])
    for level, labels in (("major", "labels"), ("minor", "minor_labels")):
        marks, numbers = result[level], result[labels]
        for block in (ticks.get("both", {}), ticks.get(level, {})):
            if block.get("axis", "both") not in (dim, "both"):
                continue
            for src, dst in (
                (side, "visible"),
                ("length", "length"),
                ("direction", "direction"),
                ("width", "stroke"),
                ("colors", "color"),
                ("color", "color"),
            ):
                if src in block:
                    marks[dst] = block[src]
            for src, dst in (
                ("label" + side, "visible"),
                ("labelsize", "size"),
                ("pad", "pad"),
                ("labelrotation", "rotation"),
                ("colors", "color"),
                ("labelcolor", "color"),
            ):
                if src in block:
                    numbers[dst] = block[src]
    return merge(result, overrides.get("sides", {}).get(side, {}))


def tick_values(axis, level, marks, labels, limits):
    """Use data coordinates, retaining native logarithmic and fixed formatters."""
    manual = "positions" in marks
    values = np.asarray(
        marks["positions"] if manual else getattr(axis, "get_" + level + "ticklocs")(),
        dtype=float,
    )
    lo, hi = sorted(limits)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or len(set(values)) != len(values)
    ):
        raise ValueError("tick positions must be a unique finite vector")
    if manual and np.any((values < lo) | (values > hi)):
        raise ValueError(f"tick positions exceed [{lo}, {hi}]")
    formatter = getattr(axis, "get_" + level + "_formatter")()
    if "text" in labels:
        text = labels["text"]
    elif "format" in labels or manual:
        text = [format(x, labels.get("format", "g")) for x in values]
    else:
        text = formatter.format_ticks(values)
        # Keep the scientific multiplier when the native label artists are hidden.
        if formatter.get_offset():
            for precision in range(3, 18):
                text = [format(x, f".{precision}g") for x in values]
                if len(set(text)) == len(text):
                    break
        if level == "minor" and labels["visible"] and not any(text):
            text = [format(x, "g") for x in values]
    if isinstance(text, str) or len(values) != len(text):
        raise ValueError(f"{level} labels and positions must have equal length")
    return [(float(x), str(t)) for x, t in zip(values, text) if lo <= x <= hi]


def draw_side(ax, side, settings, band, cid, props, tick_slot=None):
    horizontal = side in ("top", "bottom")
    high = side in ("top", "right")
    sign = 1 if high else -1
    axis = ax.xaxis if horizontal else ax.yaxis
    limits = ax.get_xlim() if horizontal else ax.get_ylim()
    transform = ax.get_xaxis_transform() if horizontal else ax.get_yaxis_transform()
    frame = settings["frame"]
    if (
        not isinstance(frame["visible"], bool)
        or not np.isfinite(frame["stroke"])
        or frame["stroke"] <= 0
    ):
        raise ValueError(f"{cid}: invalid frame")
    edge = ax.spines[side]
    edge.set_visible(frame["visible"])
    edge.set_linewidth(frame["stroke"])
    edge.set_color(frame["color"])
    if "dash" in frame:
        edge.set_linestyle((0, tuple(frame["dash"])))
    edge.set_gid(cid + ".frame")
    levels = []
    for level, key in (("major", "labels"), ("minor", "minor_labels")):
        marks, numbers = settings[level], settings[key]
        if (
            not isinstance(marks["visible"], bool)
            or not isinstance(numbers["visible"], bool)
            or not np.isfinite(
                [marks["length"], marks["stroke"], numbers["size"], numbers["pad"]]
            ).all()
            or numbers["size"] <= 0
            or numbers["pad"] < 0
            or marks["direction"] not in ("in", "out", "inout")
            or min(marks["length"], marks["stroke"]) <= 0
        ):
            raise ValueError(f"{cid}.{level}: invalid direction, length or stroke")
        ticks = TickLevel(
            marks["visible"],
            marks["direction"],
            marks["length"],
            marks["stroke"],
            marks.get("color", frame["color"]),
            (),
        )
        levels.append(
            (level, ticks, numbers, tick_values(axis, level, marks, numbers, limits))
        )
    reach = max(t.reach[1] for _, t, _, _ in levels)
    space = tick_slot["label_start"] if tick_slot else band["space"]
    if reach > space:
        raise ValueError(f"{cid}: outward ticks exceed named band")
    issued = set()
    artists = []
    for level, tick, numbers, values in levels:
        inner, outer = tick.reach
        # The label strip starts after any outward marks. Edge padding is
        # measured inward from the selected edge of that strip, in points.
        start = tick_slot["label_start"] if tick_slot else reach
        distance = sign * (start + numbers["pad"])
        va = "center"
        if horizontal:
            near = "bottom" if high else "top"
            va = near
            if tick_slot:
                va = numbers.get("va", "center")
                end = tick_slot["box"].h
                if va == "center":
                    distance = sign * ((start + end) / 2 + numbers["pad"])
                elif va not in ("top", "bottom"):
                    raise ValueError(
                        f"{cid}: expected top, center or bottom for label va"
                    )
                elif va != near:
                    distance = sign * (end - numbers["pad"])
        offset = (0, distance) if horizontal else (distance, 0)
        for value, text in values:
            anchor = (value, int(high)) if horizontal else (int(high), value)
            if tick.visible:
                if value in issued:
                    raise ValueError(f"{cid}: coincident tick at {value}")
                issued.add(value)
                # A unit segment is translated to the data anchor at draw time.
                # Length stays in points through changes of DPI and output backend.
                tr = (
                    Affine2D().scale(1 / 72)
                    + ax.figure.dpi_scale_trans
                    + ScaledTranslation(*anchor, transform)
                )
                a, b = -sign * inner, sign * outer
                xy = ([0, 0], [a, b]) if horizontal else ([a, b], [0, 0])
                line = Line2D(
                    *xy,
                    transform=tr,
                    color=tick.color,
                    linewidth=tick.stroke,
                    solid_capstyle="butt",
                    zorder=50,
                    clip_on=False,
                    gid=cid + "." + level,
                )
                ax.add_artist(line)
            if numbers["visible"] and text:
                artist = ax.annotate(
                    text,
                    anchor,
                    xycoords=transform,
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=numbers["size"],
                    color=numbers.get("color", frame["color"]),
                    rotation=numbers.get("rotation", 0),
                    ha="center" if horizontal else ("left" if high else "right"),
                    va=va,
                    clip_on=False,
                    annotation_clip=False,
                    gid=cid + "." + level + ".labels",
                )
                artist.set(**props)
                if "font" in numbers:
                    family = numbers["font"]
                    from ...fonts import alias_of, match_font
                    if isinstance(family, str) and alias_of(family):
                        family = match_font(family)["family"]
                    artist.set_fontfamily(family)
                artists.append(artist)
    return reach, artists


def decorate_panel(fig, name, plan, sides):
    ax = fig.axes[name].ax
    spec = plan["axes"][name]
    node = fig.frame[name]
    overrides = fig._publication_overrides.get(name, {})
    layout = plan["components"] if "tick_components" in plan else None
    for dim in ("x", "y"):
        for level, style in node["guides"][dim].items():
            if "grid" not in overrides:
                if style["visible"]:
                    ax.grid(which=level, axis=dim, **style)
                else:
                    ax.grid(False, which=level, axis=dim)
    ax.set_axisbelow(True)
    ax.tick_params(
        which="both",
        top=False,
        bottom=False,
        left=False,
        right=False,
        labelleft=False,
        labeltop=False,
        labelright=False,
        labelbottom=False,
    )
    ax.xaxis.offsetText.set_visible(False)
    ax.yaxis.offsetText.set_visible(False)
    # References are guides. Their positions must never expand the data limits.
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())
    for ref in node["references"]:
        if ref["axis"] not in ("x", "y"):
            raise ValueError(f"{name}: invalid reference axis")
        style = {k: v for k, v in ref.items() if k not in ("axis", "value")}
        (ax.axhline if ref["axis"] == "y" else ax.axvline)(ref["value"], **style)
    artists = []
    for side in ("bottom", "left", "right", "top"):
        cfg = sides[side]
        band = plan["bands"][cfg["band"]]
        cid = spec["cid"] + "." + side
        if "color" in overrides.get("spines", {}):
            cfg["frame"]["color"] = overrides["spines"]["color"]
        dim = "x" if side in ("bottom", "top") else "y"
        props = tick_label_props(node.get("ticks", {}).get(dim, {}))
        tick = plan.get("tick_components", {}).get(name, {}).get(side)
        slot = None
        space = band["space"]
        if tick:
            slot = layout[tick.cid] = tick.resolve(plan, cfg)
            # Check actual ink against the canvas, never against the label strip.
            panel = layout[spec["cid"]]["box"]
            space = {
                "bottom": plan["height"] - panel.bottom,
                "top": panel.y,
                "left": panel.x,
                "right": plan["width"] - panel.right,
            }[side]
        reach, labels = draw_side(ax, side, cfg, band, cid, props, slot)
        artists.extend(labels)
        fig._publication_edges[name, side] = (reach, labels, space)
    for item in node["annotations"]:
        opts = dict(item)
        text = opts.pop("text")
        cid = opts.pop("cid")
        opts.setdefault("fontsize", 7)
        opts.setdefault("xycoords", "axes fraction")
        artists.append(ax.annotate(text, gid=cid, **opts))
    if layout:
        return artists
    anchors = plan["anchors"]
    if ax.get_xlabel() and "xlabel_coords" not in overrides.get("labels", {}):
        ax.xaxis.set_label_coords(
            anchors["x_center"] / plan["width"],
            anchors["bottom"] / plan["height"],
            transform=fig.fig.transFigure,
        )
        ax.xaxis.label.set_va("center")
    if ax.get_ylabel() and "ylabel_coords" not in overrides.get("labels", {}):
        center = (
            1 - anchors["y_center"] / plan["height"]
            if name == "ax"
            else (ax.get_position().y0 + ax.get_position().y1) / 2
        )
        ax.yaxis.set_label_coords(
            anchors["left"] / plan["width"], center, transform=fig.fig.transFigure
        )
        ax.yaxis.label.set_va("center")
    return artists


def validate_bands(fig, renderer):
    """Check measured exterior reach on the canvas and between facing panels."""
    extents = {}
    for (name, side), (reach, labels, space) in fig._publication_edges.items():
        b = fig.axes[name].bbox
        for label in labels:
            r = label.get_window_extent(renderer)
            distance = {
                "left": b.x0 - r.x0,
                "right": r.x1 - b.x1,
                "bottom": b.y0 - r.y0,
                "top": r.y1 - b.y1,
            }[side]
            reach = max(reach, distance * 72 / fig.fig.dpi)
        if reach > space + 1e-6:
            raise ValueError(
                f"{name}.{side}: needs {reach:.2f} pt in a {space:g} pt band"
            )
        extents[name, side] = reach
    for a, b in combinations({n for n, _ in extents}, 2):
        r, s = fig.axes[a].bbox, fig.axes[b].bbox
        for x, y, p, q in ((a, b, r, s), (b, a, s, r)):
            if min(p.x1, q.x1) > max(p.x0, q.x0) + 1e-6:
                gap, first, second = q.y0 - p.y1, "top", "bottom"
            elif min(p.y1, q.y1) > max(p.y0, q.y0) + 1e-6:
                gap, first, second = q.x0 - p.x1, "right", "left"
            else:
                continue
            if (
                gap >= -1e-6
                and extents[x, first] + extents[y, second]
                > gap * 72 / fig.fig.dpi + 1e-6
            ):
                raise ValueError(
                    f"Facing bands {x}.{first} and {y}.{second} exceed their gap"
                )
