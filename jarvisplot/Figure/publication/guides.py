"""Publication design guides, measured against the original artists."""

from collections import defaultdict
from contextlib import contextmanager, ExitStack

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import PathCollection
from matplotlib.transforms import Bbox

from ...report.boxes import Box
from ...report.styles import box_guides
from ..ink import align_text
from .cards import component_slot


def groups(fig, name, ax):
    """Group dynamic artists by role. Numbers follow panel and legend order."""
    headings = fig._axis_headings.get(name, {})
    for key, prefix in (("title", "FT"), ("subtitle", "ST")):
        if key in headings:
            yield prefix, [headings[key]]
    if name == "axlogo":
        yield "CR", ax.texts
        return
    if name == "axtri":
        edges = fig._geometry["publication"].get("triangle_edges", {})
        for side in ("bottom", "right", "left"):
            for part, prefix in (("title", "TL"), ("labels", "TN")):
                role = "title" if part == "title" else "ticks"
                yield (
                    edges.get(side, {}).get(role, prefix),
                    [
                        t
                        for t in ax.texts
                        if (t.get_gid() or "").endswith(f".{side}.{part}")
                    ],
                )
        return
    if name.startswith("axc"):
        yield "CL", [ax.xaxis.label, ax.yaxis.label]
        yield "CN", [*ax.get_xticklabels(), *ax.get_yticklabels()]
        return
    plan = fig._geometry["publication"]
    titles = {
        item["spec"]["kind"]: cid
        for cid, item in plan.get("components", {}).items()
        if item["spec"].get("axis") == name
    }
    yield titles.get("XTitle", "XL"), [ax.xaxis.label]
    yield titles.get("YTitle", "YL"), [ax.yaxis.label]
    detailed = fig.frame.get("publication_guides") == "grid"
    for side in ("bottom", "left", "top", "right"):
        _, labels, _ = fig._publication_edges[name, side]
        tick = plan.get("tick_components", {}).get(name, {}).get(side)
        if detailed and tick:
            stem = plan["axes"][name]["cid"] + "." + side + "."
            for level, marker in (("major", "T"), ("minor", "M")):
                yield (
                    tick.cid.replace("T", marker),
                    [line for line in ax.lines if line.get_gid() == stem + level],
                )
            yield tick.cid.replace("T", "N"), labels
        else:
            yield "XN" if side in ("top", "bottom") else "YN", labels
    for t in ax.texts:
        if t.get_gid() and "." not in t.get_gid():
            yield t.get_gid(), [t]
    legend = ax.get_legend()
    if legend and legend.get_visible():
        yield "LG", [legend]
        if detailed and hasattr(legend._legend_box, "artist_groups"):
            yield from legend._legend_box.artist_groups()
        else:
            for text in legend.get_texts():
                yield "LI", [text]


def _ink_bounds(renderer, artists, scale, height, frame=None):
    """Measure painted pixels on a transparent layer at the native figure DPI."""
    renderer.clear()
    for artist in artists:
        if artist is not None and artist.get_visible():
            artist.draw(renderer)
    alpha = np.asarray(renderer.buffer_rgba())[:, :, 3]
    xs = np.flatnonzero(alpha.any(axis=0))
    ys = np.flatnonzero(alpha.any(axis=1))
    if not xs.size:
        return None
    if frame is not None:
        # Project painted pixel centers, then include the projected pixel radius.
        rows, cols = np.nonzero(alpha)
        along, normal = frame.local(
            (cols + 0.5) * scale, height - (alpha.shape[0] - rows - 0.5) * scale
        )
        radius = sum(map(abs, frame.tangent)) * scale / 2
        return (
            along.min() - radius,
            normal.min() - radius,
            np.ptp(along) + 2 * radius,
            np.ptp(normal) + 2 * radius,
        )
    # The renderer has an integer pixel height, unlike the physical canvas.
    return (
        xs[0] * scale,
        height - (alpha.shape[0] - ys[0]) * scale,
        (xs[-1] + 1 - xs[0]) * scale,
        (ys[-1] + 1 - ys[0]) * scale,
    )


def _edge_content(artists, renderer, frame, height):
    """Measure before rotation to avoid enveloping the whitespace between tilted labels."""
    boxes = []
    scale = 1 / renderer.points_to_pixels(1)
    for text in artists:
        angle = text.get_rotation()
        try:
            text.set_rotation(0)
            extent = text.get_window_extent(renderer)
        finally:
            text.set_rotation(angle)
        px, py = text.get_transform().transform(text.get_position())
        x, y = frame.local(px * scale, height - py * scale)
        sign = 1 if frame.tangent[0] > 0 else -1
        xs = x + sign * (extent.intervalx - px) * scale
        ys = y - sign * (extent.intervaly - py) * scale
        boxes.append(Bbox.from_extents(min(xs), min(ys), max(xs), max(ys)))
    return Bbox.union(boxes).bounds


def _outlines(overlay, plan, records, artists, dpi, components_only):
    """Draw the component grid, native layout bounds and visible marks separately."""
    styles = box_guides(plan["guides"].get("boxes", {}))
    slots = {}
    for cid, item in records.items():
        component = plan.get("components", {}).get(item.get("tick_owner", cid))
        if component is None:
            slots[cid] = component_slot(item, records, plan["grid"])
            continue
        box = component["box"]
        if "frame" in component:
            slots[cid] = Bbox.null()
            slots[cid].update_from_data_xy(component["frame"].corners(box))
            slots[cid] = slots[cid].bounds
        else:
            slots[cid] = (box.x, box.y, box.w, box.h)
        item["allocation"] = [component["spec"][key] for key in ("x", "y", "w", "h")]
    if components_only:
        return slots
    renderer = RendererAgg(1, 1, dpi)
    for style in styles:
        if not style.visible:
            continue
        if style.layer == "ink":
            renderer = RendererAgg(
                int(np.ceil(plan["width"] * dpi / 72)),
                int(np.ceil(plan["height"] * dpi / 72)),
                dpi,
            )
        drawn = set()
        for cid, record in records.items():
            owner = cid
            component = plan["components"].get(cid, {})
            frame = component.get("frame")
            if style.layer == "allocation":
                owner = record.get("tick_owner", cid)
                if owner in drawn:
                    continue
                drawn.add(owner)
                if frame:
                    box = component["box"]
                    bounds = box.x, box.y, box.w, box.h
                else:
                    bounds = slots[cid]
            elif style.layer == "content":
                bounds = (
                    _edge_content(artists[cid], renderer, frame, plan["height"])
                    if frame
                    else record["box"]
                )
            else:
                bounds = _ink_bounds(
                    renderer, artists[cid], 72 / dpi, plan["height"], frame
                )
            if bounds is None:
                continue
            x, y, width, height = bounds
            # Matplotlib scales dash lengths by stroke width. Cards use points.
            dash = (
                (0, tuple(d / style.stroke for d in style.dash)) if style.dash else "-"
            )
            patch = (
                Polygon(frame.corners(Box(*bounds)))
                if frame
                else Rectangle((x, y), width, height)
            )
            patch.set(
                fill=False,
                edgecolor=style.color,
                linewidth=style.stroke,
                linestyle=dash,
                zorder=2.5,
                gid=f"{owner}.{style.layer}",
            )
            overlay.add_patch(patch)
    return slots


def _axis_artists(ax, kind):
    """Each axis owns its frame or image. Named captions have separate CIDs."""
    if kind == "triangle":
        return [line for line in ax.lines if (line.get_gid() or "").endswith(".frame")]
    if kind == "brand":
        return list(ax.images)
    if kind == "colorbar":
        return [*ax.collections, *ax.spines.values()]
    return list(ax.spines.values())


def _background(fig, cleanup=None):
    for ax in fig.fig.axes:
        if cleanup is not None:
            cleanup.callback(ax.patch.set_visible, ax.patch.get_visible())
        ax.patch.set_visible(False)
    background = fig.fig.add_axes([0, 0, 1, 1], zorder=-4000)
    if cleanup is not None:
        cleanup.callback(background.remove)
    background.set_axis_off()
    return background


@contextmanager
def report_guides(fig, view):
    """Keep the grid behind native artwork and restore the figure after export."""
    with ExitStack() as cleanup:
        previous = fig.frame.get("publication_guides")
        if previous is None:
            cleanup.callback(fig.frame.pop, "publication_guides")
        else:
            cleanup.callback(fig.frame.update, publication_guides=previous)
        fig.frame["publication_guides"] = view
        background = _background(fig, cleanup) if view == "layout" else None
        records = design(fig, require_tags=view == "grid", background=background)
        cleanup.callback(fig.fig.axes[-1].remove)
        yield records


def design(fig, *, require_tags=False, background=None):
    """Place tags and return their component bounds before drawing the overlay."""
    if any(a.get_label() == "publication-guides" for a in fig.fig.axes):
        return
    plan = fig._geometry["publication"]
    w, h = plan["width"], plan["height"]
    g = plan["guides"]
    components_only = fig.frame.get("publication_guides") == "components"
    default = "layout" if "tick_components" in plan else "grid"
    layout_view = fig.frame.get("publication_guides", default) == "layout"
    if layout_view:
        from .reference import component_layout, draw_layout, draw_legend_grid

        layout, appearance = component_layout(plan)
        if background is None:
            background = _background(fig)
        g = {**g, **appearance}
    mw, mh, cell, gap = plan["grid"]
    renderer = RendererAgg(1, 1, fig.fig.dpi)
    fig.fig.draw(renderer)
    overlay = fig.fig.add_axes([0, 0, 1, 1], label="publication-guides", zorder=4000)
    overlay.set_axis_off()
    overlay.set_xlim(0, w)
    overlay.set_ylim(h, 0)
    grid = background if background is not None else overlay
    grid.set_xlim(0, w)
    grid.set_ylim(h, 0)
    if not components_only:
        for vertical, length, step in ((True, w, mw), (False, h, mh)):
            for start in np.arange(0, length, step + gap):
                if start:
                    shade = grid.axvspan if vertical else grid.axhspan
                    shade(
                        start - gap,
                        start,
                        color=g["gutter"],
                        alpha=g.get("gutter_alpha", 0.35),
                        lw=0,
                    )
                for x in np.arange(start, start + step + 0.1, cell):
                    line = grid.axvline if vertical else grid.axhline
                    line(x, color=g["grid"], alpha=g.get("grid_alpha", 0.62), lw=0.22)
    scale = 72 / fig.fig.dpi
    records, ink_artists = {}, {}
    occupied, labels = [], []
    data_points = []
    paths = []
    legend_items = {}
    counts = defaultdict(int)
    for name, adapter in fig.axes.items():
        ax = getattr(adapter, "ax", adapter)
        spec = plan["axes"][name]
        bounds = ax.get_position()
        x, y = bounds.x0 * w, (1 - bounds.y1) * h
        ink_artists[spec["cid"]] = _axis_artists(ax, spec["kind"])
        labels.append((spec["cid"], x, y, g["size"], None))
        if spec["cid"] in records:
            raise ValueError(f"Duplicate publication component {spec['cid']}")
        records[spec["cid"]] = {
            "box": [x, y, bounds.width * w, bounds.height * h],
            "allocation": [spec[key] for key in ("x", "y", "w", "h")],
            "role": spec["kind"],
        }
        if layout_view:
            paths.extend(
                (line.get_transform() - overlay.transData).transform_path(
                    line.get_path()
                )
                for line in ax.lines
                if line.get_visible() and len(line.get_path()) > 2
            )
        for collection in ax.collections:
            if collection.get_visible() and isinstance(collection, PathCollection):
                points = collection.get_offset_transform().transform(
                    collection.get_offsets()
                )
                data_points.append(overlay.transData.inverted().transform(points))
        if spec["kind"] in ("brand", "colorbar"):
            area = Bbox.from_bounds(x, y, bounds.width * w, bounds.height * h)
            occupied.append(area.padded(-0.6) if layout_view else area)
        legend = legend_id = None
        for prefix, artists in groups(fig, name, ax):
            boxes, sizes = [], set()
            for artist in artists:
                if artist is None or not artist.get_visible():
                    continue
                b = artist.get_window_extent(renderer)
                if prefix.startswith(("XT", "YT", "XM", "YM", "RT", "RM")) and hasattr(
                    artist, "get_linewidth"
                ):
                    b = b.padded(artist.get_linewidth() / (2 * scale))
                if b.width and b.height:
                    if hasattr(artist, "get_fontsize"):
                        sizes.add(artist.get_fontsize())
                    boxes.append(
                        Bbox.from_extents(
                            b.x0 * scale,
                            h - b.y1 * scale,
                            b.x1 * scale,
                            h - b.y0 * scale,
                        )
                    )
            if not boxes:
                continue
            bounds = Bbox.union(boxes)
            if (
                components_only
                and prefix[-1].isdigit()
                and prefix not in plan.get("components", {})
            ):
                occupied.extend(boxes)
                continue
            counts[prefix] += 1
            cid = prefix if prefix[-1].isdigit() else f"{prefix}{counts[prefix]:02d}"
            if cid in records:
                raise ValueError(f"Duplicate publication component {cid}")
            ink_artists[cid] = tuple(artists)
            records[cid] = {
                "box": list(bounds.bounds),
                "sizes": sorted(sizes),
                "parent": legend_id if prefix == "LI" else None,
                "role": prefix,
            }
            if cid.startswith(("XM", "YM", "XN", "YN", "RM", "RN")):
                owner = cid[0] + "T" + cid[2:]
                if owner in plan.get("components", {}):
                    records[cid]["tick_owner"] = owner
            size = g["size"] if components_only else g["detail_size"]
            labels.append((cid, bounds.x0, bounds.y0, size, bounds))
            if prefix == "LG":
                legend = bounds
                legend_id = cid
                occupied.append(bounds.padded(-0.6) if layout_view else bounds)
            elif prefix == "LI" and legend is not None:
                legend_items[cid] = legend
            else:
                occupied.extend(boxes)
    if layout_view:
        if "RA01" in layout:
            bottom = layout["AX01"]["box"].bottom
            grid.axhspan(bottom, layout["RA01"]["box"].y, color=appearance["gap"], lw=0)
        draw_legend_grid(grid, layout, appearance, cell)
        draw_layout(
            overlay, layout, appearance, renderer, scale, occupied, data_points, paths
        )
        return layout

    slots = _outlines(overlay, plan, records, ink_artists, fig.fig.dpi, components_only)
    occupied = [b.padded(0.7) for b in occupied]
    # Reserve each entry's row before placing the enclosing legend tag.
    labels.sort(key=lambda entry: entry[0].startswith("LG"))
    for cid, x, y, size, group in labels:
        tag = overlay.text(
            x,
            y,
            cid,
            va="top",
            ha="left",
            color=g["text"],
            size=size,
            bbox=dict(boxstyle="square,pad=0.1", fc=g["outline"], ec="none"),
        )
        align_text(tag)
        ext = tag.get_window_extent(renderer)
        tw, th = ext.width * scale + 1.5, ext.height * scale + 1.5
        x = min(max(0, x), w - tw)
        y = min(max(0, y), h - th)
        candidates = []
        if not components_only and group is not None:
            # Put the tag just outside the grid allocation, clear of tick values.
            left, top, _, height = slots[cid]
            if cid.startswith(("YN", "XN", "TN", "CN", "XL")):
                candidates.extend(
                    [
                        (left - tw - 1, y),
                        (left - tw - 1, top - th - 1),
                        (left - tw - 1, top + th + 1),
                    ]
                )
            if cid not in legend_items:
                candidates.extend([(left, top - th - 1), (left, top + height + 1)])
        candidates.append((x, y))
        if cid in legend_items:
            legend = legend_items[cid]
            entries = [
                entry for entry in labels if legend_items.get(entry[0]) is legend
            ]
            # Keep tags beside vertically stacked entries and below horizontal ones.
            if len({round(entry[2], 1) for entry in entries}) > 1:
                candidates.append((legend.x0 - tw - 1, y))
            else:
                candidates.append((x, legend.y1 + 1))
        if cid.startswith(("YN", "XN", "TN", "CN")):
            candidates.extend(
                [(x - tw - 1, y), (x - tw - 2, y + 1), (x - tw - 1, y + th)]
            )
        if group is None:
            candidates.extend([(x, y - th - 1), (x - tw - 1, y)])
        else:
            # Prefer the outside edge of the label group, away from the plotted data.
            candidates.extend(
                [(x, y - th - 1), (x - tw - 1, y), (x, group.y1 + 1), (group.x1 + 1, y)]
            )
        for n in range(1, 5):
            candidates.extend(
                [(x, y - n * th), (x - n * tw, y), (x, y + n * th), (x + n * tw, y)]
            )
        # Diagonals are useful when the corner is shared by axes, ticks and labels.
        for n in (1, 2):
            for dx in (-tw, tw):
                for dy in (-th, th):
                    candidates.append((x + dx * n, y + dy * n))
        # A tall legend can occupy every nearby candidate along the right axis.
        # Search beyond its edges before dropping a required diagnostic tag.
        if require_tags and "LG01" in slots:
            for n in range(1, int(h / th) + 1):
                for step in (0, -1, 1, -2, 2):
                    candidates.extend(
                        [
                            (x + step * tw, y - n * th),
                            (x + step * tw, y + n * th),
                        ]
                    )
        for u, v in candidates:
            slot = Bbox.from_bounds(u, v, tw, th)
            if (
                u >= 0
                and v >= 0
                and slot.x1 <= w
                and slot.y1 <= h
                and not slot.count_overlaps(occupied)
                and not any(
                    slot.padded(2).count_contains(points) for points in data_points
                )
            ):
                tag.set_position((u + 0.75, v + 0.75))
                occupied.append(slot)
                break
        else:
            # A crowded guide must never move a data artist or change the export size.
            tag.remove()
            if require_tags:
                raise ValueError(f"No free space for the {cid} design tag")
    return records
