"""Faint column grid drawn only for ``jplot --design``.

The grid is a layout underlay, not part of the debug dimension overlay.
Paper and Gambit figures use one column module, 13.25 mm, and one gutter,
1 mm. A span fills its own canvas with that ratio:

  1x1 = 12 columns + 11 gutters
  2x1 =  6 columns +  5 gutters
  3x1 =  4 columns +  3 gutters
  4x1 =  3 columns +  2 gutters
  6x1 =  2 columns +  1 gutter

A canvas that is not yet the ideal span width keeps the ratio and stretches
to the figure edge, so the underlay still meets the border. Web, Swiss pie
and forest figures use the column geometry they already solved. Horizontal
lines repeat at the column width. 4x1 is a narrower span of the same module,
not a second column size.
"""

from __future__ import annotations

import re

from matplotlib.patches import Rectangle


PAPER_COLUMN_MM = 13.25
PAPER_GUTTER_MM = 1.0
SPAN_COLUMNS = {1: 12, 2: 6, 3: 4, 4: 3, 6: 2}
_SPAN = re.compile(r"(\d+)x\d+$")
# 20 mm margins on A4 leave 170 mm. 12×13.25 + 11×1 = 170.
_IDEAL_MM = ((12, 170.0), (6, 84.5), (4, 56.0), (3, 41.75), (2, 27.5))
_LABEL = "design-grid"


def span_columns(family: str) -> int | None:
    """Column count for a ``a4paper_2x1`` / ``web3x1`` / ``gambit_4x1`` family."""
    match = _SPAN.search(family or "")
    if match is None:
        return None
    return SPAN_COLUMNS.get(int(match.group(1)))


def columns_for_width(width_mm: float) -> int:
    """Closest standard span when the style name does not say which one."""
    return min(_IDEAL_MM, key=lambda item: abs(item[1] - width_mm))[0]


def gutter_columns(total: float, count: int, column: float, gutter: float):
    """Fit ``count`` columns and their gutters across ``total``, keeping the ratio.

    Returns ``(bands, column_width)`` with each band a ``(start, end)`` pair
    in units of ``total``.
    """
    if count < 1 or total <= 0:
        return (), 0.0
    if gutter <= 0:
        width = total / count
        step = width / total
        return tuple((index * step, (index + 1) * step) for index in range(count)), width
    gap = total / (count * (column / gutter) + (count - 1))
    width = gap * (column / gutter)
    bands = []
    cursor = 0.0
    for _ in range(count):
        bands.append((cursor / total, (cursor + width) / total))
        cursor += width + gap
    return tuple(bands), width


def margined_columns(total: float, count: int, margin: float):
    """Equal columns inset by ``margin`` on both sides. No gutter."""
    if count < 1 or total <= 0:
        return (), 0.0
    width = (total - 2 * margin) / count
    bands = []
    cursor = margin
    for _ in range(count):
        bands.append((cursor / total, (cursor + width) / total))
        cursor += width
    return tuple(bands), width


def _boundaries(bands):
    edges = []
    for start, end in bands:
        for value in (start, end):
            if not edges or abs(edges[-1] - value) > 1e-6:
                edges.append(value)
    return edges


def resolve_grid(fig):
    """Return ``(bands, pitch)`` in figure fractions. ``pitch`` is one column high."""
    canvas = fig.fig
    width_in, height_in = (float(value) for value in canvas.get_size_inches())
    width_mm, height_mm = width_in * 25.4, height_in * 25.4
    layout = getattr(fig, "forest_layout", None)
    if isinstance(layout, dict) and layout.get("geometry", {}).get("grid_lines_mm"):
        lines = [float(value) for value in layout["geometry"]["grid_lines_mm"]]
        total = float(layout["width_mm"])
        tall = float(layout["height_mm"])
        bands = tuple((lines[i] / total, lines[i + 1] / total) for i in range(len(lines) - 1))
        pitch = (lines[1] - lines[0]) / tall if len(lines) > 1 and tall else 0.0
        return bands, pitch

    geometry = getattr(fig, "_geometry", None) or {}
    if geometry.get("column_gap_px") and geometry.get("columns"):
        from ..web_style import CSS_DPI

        total = width_in * CSS_DPI
        tall = height_in * CSS_DPI
        track = geometry.get("track_width_px")
        gap = float(geometry["column_gap_px"])
        if not track:
            page = float(geometry.get("page_width_px") or 0)
            inset = float(geometry.get("page_inset_px") or 0)
            tracks = int(geometry.get("page_columns") or 12)
            track = (page - 2 * inset - (tracks - 1) * gap) / tracks if page else total / int(geometry["columns"])
        bands, width = gutter_columns(total, int(geometry["columns"]), float(track), gap)
        return bands, (width / tall if tall else 0.0)

    if geometry.get("grid_columns") and "margin_mm" in geometry:
        bands, width = margined_columns(
            width_mm, int(geometry["grid_columns"]), float(geometry["margin_mm"])
        )
        return bands, (width / height_mm if height_mm else 0.0)

    count = span_columns(getattr(fig, "_style_family", "") or "")
    if count is None:
        count = columns_for_width(width_mm)
    bands, width = gutter_columns(width_mm, count, PAPER_COLUMN_MM, PAPER_GUTTER_MM)
    return bands, (width / height_mm if height_mm else 0.0)


def draw_design_grid(fig) -> None:
    """Draw the column underlay. A second call does nothing. Never raises."""
    if "publication" in (getattr(fig, "_geometry", None) or {}):
        from .publication.render import design

        design(fig)
        return
    try:
        _draw(fig)
    except Exception as exc:
        logger = getattr(fig, "logger", None)
        warn = getattr(logger, "debug", None)
        if callable(warn):
            try:
                warn(f"design grid skipped: {exc}")
            except Exception:
                pass


def _draw(fig) -> None:
    canvas = fig.fig
    if any(ax.get_label() == _LABEL for ax in canvas.axes):
        return
    bands, pitch = resolve_grid(fig)
    if not bands:
        return
    # Above the opaque axes face, under the debug overlay (zorder 10000).
    # A grid behind the face would disappear on every filled axes and on a
    # full-bleed pie.
    overlay = canvas.add_axes([0, 0, 1, 1], label=_LABEL, zorder=4000)
    overlay.set_xlim(0.0, 1.0)
    overlay.set_ylim(0.0, 1.0)
    overlay.set_axis_off()
    overlay.patch.set_alpha(0.0)
    line = {
        "color": "#6E8CA8",
        "linewidth": 0.4,
        "alpha": 0.55,
        "solid_capstyle": "butt",
        "clip_on": False,
        "zorder": 2,
    }
    fill = {"facecolor": "#6E8CA8", "edgecolor": "none", "alpha": 0.08, "lw": 0, "zorder": 1}
    for index, (start, end) in enumerate(bands):
        patch = Rectangle((start, 0.0), end - start, 1.0, **fill)
        patch.set_gid(f"design-band-{index:02d}")
        overlay.add_patch(patch)
    for index, position in enumerate(_boundaries(bands)):
        artist, = overlay.plot([position, position], [0.0, 1.0], **line)
        artist.set_gid(f"design-line-v-{index:02d}")
    if pitch <= 0:
        return
    position = pitch
    index = 0
    while position < 1.0 - 1e-4:
        artist, = overlay.plot([0.0, 1.0], [position, position], **line)
        artist.set_gid(f"design-line-h-{index:02d}")
        index += 1
        position += pitch
