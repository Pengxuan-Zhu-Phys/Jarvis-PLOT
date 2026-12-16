"""Publication design guides, measured against the original artists."""

from collections import defaultdict

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import Rectangle
from matplotlib.collections import PathCollection
from matplotlib.transforms import Bbox

from ..ink import align_text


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
        for side in ("bottom", "right", "left"):
            for part, prefix in (("title", "TL"), ("labels", "TN")):
                yield (
                    prefix,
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
    yield "XL", [ax.xaxis.label]
    yield "YL", [ax.yaxis.label]
    for side in ("bottom", "left", "top", "right"):
        _, labels, _ = fig._publication_edges[name, side]
        yield "XN" if side in ("top", "bottom") else "YN", labels
    for t in ax.texts:
        if t.get_gid() and "." not in t.get_gid():
            yield t.get_gid(), [t]
    legend = ax.get_legend()
    if legend:
        yield "LG", [legend]
        for text in legend.get_texts():
            yield "LI", [text]


def design(fig):
    """Add the actual Report module lines, gutters and named allocations."""
    if any(a.get_label() == "publication-guides" for a in fig.fig.axes):
        return
    plan = fig._geometry["publication"]
    w, h = plan["width"], plan["height"]
    g = plan["guides"]
    components_only = fig.frame.get("publication_guides") == "components"
    mw, mh, cell, gap = plan["grid"]
    renderer = RendererAgg(1, 1, fig.fig.dpi)
    fig.fig.draw(renderer)
    overlay = fig.fig.add_axes([0, 0, 1, 1], label="publication-guides", zorder=4000)
    overlay.set_axis_off()
    overlay.set_xlim(0, w)
    overlay.set_ylim(h, 0)
    if not components_only:
        for vertical, length, step in ((True, w, mw), (False, h, mh)):
            for start in np.arange(0, length, step + gap):
                if start:
                    shade = overlay.axvspan if vertical else overlay.axhspan
                    shade(start - gap, start, color=g["gutter"], alpha=0.35, lw=0)
                for x in np.arange(start, start + step + 0.1, cell):
                    line = overlay.axvline if vertical else overlay.axhline
                    line(x, color=g["grid"], alpha=0.62, lw=0.22)
    scale = 72 / fig.fig.dpi
    occupied, labels = [], []
    data_points = []
    legend_items = {}
    counts = defaultdict(int)
    for name, adapter in fig.axes.items():
        ax = getattr(adapter, "ax", adapter)
        spec = plan["axes"][name]
        bounds = ax.get_position()
        x, y = bounds.x0 * w, (1 - bounds.y1) * h
        if not components_only:
            overlay.add_patch(
                Rectangle(
                    (x, y),
                    bounds.width * w,
                    bounds.height * h,
                    fill=False,
                    ec=g["outline"],
                    lw=0.45,
                )
            )
        labels.append((spec["cid"], x, y, g["size"], None))
        if components_only:
            for collection in ax.collections:
                if collection.get_visible() and isinstance(collection, PathCollection):
                    points = collection.get_offset_transform().transform(
                        collection.get_offsets()
                    )
                    data_points.append(overlay.transData.inverted().transform(points))
        if spec["kind"] == "brand" or (components_only and spec["kind"] == "colorbar"):
            occupied.append(Bbox.from_bounds(x, y, bounds.width * w, bounds.height * h))
        legend = None
        for prefix, artists in groups(fig, name, ax):
            boxes = []
            for artist in artists:
                if artist is None or not artist.get_visible():
                    continue
                b = artist.get_window_extent(renderer)
                if b.width and b.height:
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
            if components_only and prefix[-1].isdigit():
                occupied.extend(boxes)
                continue
            counts[prefix] += 1
            cid = prefix if prefix[-1].isdigit() else f"{prefix}{counts[prefix]:02d}"
            size = g["size"] if components_only else g["detail_size"]
            labels.append((cid, bounds.x0, bounds.y0, size, bounds))
            if prefix == "LG":
                legend = bounds
                occupied.append(bounds)
            elif components_only and prefix == "LI" and legend is not None:
                legend_items[cid] = legend
            else:
                occupied.extend(boxes)
    if components_only:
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
        candidates = [(x, y)]
        if components_only:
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
        if components_only and group is not None:
            # Prefer the outside edge of the label group, away from the plotted data.
            candidates.extend(
                [(x, y - th - 1), (x - tw - 1, y), (x, group.y1 + 1), (group.x1 + 1, y)]
            )
        elif group is not None:
            candidates.extend(
                [
                    (x, y - th - 0.2),
                    (x - tw - 0.2, y),
                    (x, group.y1 + 0.2),
                    (group.x1 + 0.2, y),
                ]
            )
        for n in range(1, 5):
            candidates.extend(
                [(x, y - n * th), (x - n * tw, y), (x, y + n * th), (x + n * tw, y)]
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
