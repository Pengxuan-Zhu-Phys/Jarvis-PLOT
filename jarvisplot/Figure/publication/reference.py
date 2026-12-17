"""Draw the declared component layout over a native publication figure."""

from collections import defaultdict

from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Bbox

from ..ink import align_text


def component_layout(plan):
    """Use the same declared boxes for the reference table and design overlay."""
    return plan["components"], plan["appearance"]


def draw_legend_grid(grid, records, appearance, cell):
    """Replace the page grid under the legend with each group's local grid."""
    if "GP01" not in records:
        return
    outer = records["LG01"]["box"]
    gap = records["LG01"]["spec"]["gutter_pt"]
    grid.add_patch(
        Rectangle(
            (outer.x, outer.y),
            outer.w,
            outer.h,
            lw=0,
            facecolor=grid.figure.get_facecolor(),
            zorder=3,
        )
    )
    style = dict(
        color=appearance["grid"], alpha=appearance["grid_alpha"], lw=0.22, zorder=4
    )

    def gutter(x, y, w, h):
        if w and h:
            grid.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    h,
                    facecolor=appearance["gutter"],
                    alpha=appearance["gutter_alpha"],
                    lw=0,
                    zorder=4,
                    gid="LG01.gutter",
                )
            )

    gutter(outer.x, outer.y, outer.w, gap)
    gutter(outer.x, outer.bottom - gap, outer.w, gap)
    gutter(outer.x, outer.y + gap, gap, outer.h - 2 * gap)
    for slot in records.values():
        if slot["spec"].get("kind") != "LegendGroup":
            continue
        box = slot["box"]
        gutter(box.right, box.y, gap, outer.h - 2 * gap)
        for i in range(1, round(box.w / cell)):
            x = box.x + i * cell
            grid.plot([x, x], [box.y, box.bottom], **style)
        for i in range(1, round(box.h / cell)):
            y = box.y + i * cell
            grid.plot([box.x, box.right], [y, y], **style)


def _positions(x, y, width, height, edge, bottom, legend=None):
    """Prefer the shared corner, then its outer edges, before moving along a guide."""
    if edge == "below":
        yield x, bottom
    xs = (x - width, x) if edge == "left" else (x, x - width)
    above = edge == "above"
    for top in (y - height, y) if above else (y, y - height):
        for left in xs:
            yield left, top
    if legend is not None:
        # Labels for inner columns may need to sit beyond the entire legend.
        for row in range(4):
            for shift in (0, -1, 1, -2, 2):
                left = x + shift * (width + 1)
                yield left, legend.bottom + 1 + row * (height + 1)
                yield left, legend.y - (row + 1) * (height + 1)
    for offset in range(1, int(height * 7) + 1):
        for left in xs:
            yield left, y + offset
            yield left, y - height - offset
    for i in range(1, 8):
        for top in (y, y - height):
            yield x + i * width / 2, top
            yield x - (i + 2) * width / 2, top


def draw_layout(overlay, records, appearance, renderer, scale, occupied, points, paths):
    """One coloured frame per distinct slot and a single tag per shared origin."""
    corners = defaultdict(list)
    seen = set()
    for cid, entry in records.items():
        box = entry["box"]
        if "frame" in entry:
            frame = entry["frame"]
            vertices = frame.corners(box)
            # The corner nearest the start of the upright text can be the far vertex.
            corner = vertices[0 if frame.tangent[0] > 0 else 2]
            corners[corner].append(cid)
            overlay.add_patch(
                Polygon(
                    vertices,
                    fill=False,
                    linewidth=appearance["stroke"],
                    edgecolor=entry["color"],
                    zorder=2.5,
                    gid=cid + ".slot",
                )
            )
            continue
        corners[box.x, box.y].append(cid)
        if box in seen:
            continue
        seen.add(box)
        stroke = appearance["stroke"]
        if not box.w or not box.h:
            overlay.plot(
                [box.x, box.right],
                [box.y, box.bottom],
                color=entry["color"],
                linewidth=stroke,
                zorder=2.5,
                gid=cid + ".slot",
            )
            continue
        viewport = entry["spec"].get("kind") == "triangle" and "TE01" in records
        overlay.add_patch(
            Rectangle(
                (box.x + stroke / 2, box.y + stroke / 2),
                box.w - stroke,
                box.h - stroke,
                fill=False,
                linestyle="--" if viewport else "-",
                alpha=0.42 if viewport else 1,
                linewidth=stroke,
                edgecolor=entry["color"],
                zorder=2.5,
                gid=cid + ".slot",
            )
        )
    cfg = appearance["tag"]
    pad = cfg["padding"]
    canvas = records["FG01"]["box"]
    busy = [b.padded(0.6) for b in occupied]

    # Reserve explicit outer edges before placing free labels in the gaps.
    def priority(pair):
        (x, y), ids = pair
        return records[ids[0]]["edge"] == "inside", y, x

    for (x, y), ids in sorted(corners.items(), key=priority):
        entry = records[ids[0]]
        color = entry["color"]
        tag = overlay.text(
            x,
            y,
            "  ".join(ids),
            va="top",
            ha="left",
            size=cfg["size"],
            color=cfg["text"],
            family="DejaVu Sans Mono",
            weight="bold",
            bbox=dict(boxstyle=f"square,pad={pad / cfg['size']}", fc=color, ec="none"),
            zorder=4,
        )
        align_text(tag)
        ext = tag.get_window_extent(renderer)
        tw = ext.width * scale + 2 * pad
        th = max(ext.height * scale, cfg["size"]) + 2 * pad
        best = None
        legend = None
        if "GP01" in records and "Legend" in entry["spec"]["kind"]:
            legend = records["LG01"]["box"]
        for u, v in _positions(
            x, y, tw, th, entry["edge"], entry["box"].bottom, legend
        ):
            if u < 0 or v < 0 or u + tw > canvas.w or v + th > canvas.h:
                continue
            target = Bbox.from_bounds(u, v, tw, th)
            if target.count_overlaps(busy) or any(
                target.padded(1).count_contains(p) for p in points
            ):
                continue
            # Dense panels may leave no completely clear corner. Prefer the
            # closest open edge and penalize covering curves, never text.
            distance = max(0, u - x, x - u - tw) + max(0, v - y, y - v - th)
            if entry["edge"] == "below" and v == entry["box"].bottom:
                distance = 0
            if v + th < y and entry["edge"] == "inside":
                distance += th
            cost = distance + 1.5 * th * any(
                path.intersects_bbox(target.padded(-0.15), filled=False)
                for path in paths
            )
            if best is None or cost < best[0]:
                best = cost, target
                if cost == 0:
                    break
        if best is None:
            raise ValueError(f"No free space for component tag {ids}")
        _, target = best
        u, v = target.x0, target.y0
        tag.set_position((u + pad, v + pad))
        busy.append(target)
        if not target.contains(x, y):
            overlay.plot(
                [x, min(max(x, u), u + tw)],
                [y, min(max(y, v), v + th)],
                color=color,
                lw=0.32,
                zorder=3,
            )
