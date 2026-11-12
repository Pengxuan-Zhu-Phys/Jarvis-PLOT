#!/usr/bin/env python3
"""Design-reference debug overlay for Jarvis-PLOT figures.

When a figure is rendered with ``debug: true`` in the YAML, this module draws a
dimension overlay on top of the finished figure: every axes defined by the style
card is outlined and annotated with

  - its name (``ax`` / ``axc`` / ``axtri`` / ``ax0`` ...),
  - its position rect ``[left, bottom, width, height]`` in figure fractions
    (exactly the ``Frame.axes.<name>.rect`` value from the style JSON card), and
  - its width / height converted to centimetres from ``figure.figsize``.

Every axes gets its top / bottom distance to the figure edges, drawn against
its own right border; the primary axes additionally gets the left inset, and
colorbar axes get a gap dimension to the primary axes.  Numbered subplot axes
(``ax0``, ``ax1``, ...) share one staggered column instead, since they sit in
a stack and end at the same x.  The per-axes geometry is collected into one
ordered panel anchored inside the primary ``ax`` (or the first available
primary-style axes).  Keeping this information in one place prevents small
helper axes such as ``axlogo`` from being covered by their own annotations.

Nothing here decides what an annotation looks like.  Geometry is computed
below; every appearance kwarg is splatted out of a block named after the
matplotlib callable it feeds -- ``cfg["cap"]["plot"]``, ``cfg["border"]
["Rectangle"]``, ``cfg["hlabel"]["text"]`` -- which a style card's ``Debug``
block, or one figure's YAML ``debug:`` mapping, may replace wholesale.  See
:mod:`jarvisplot.Figure.debug_config`.

The overlay never participates in data rendering; it is a read-only annotation
layer added just before the figure is saved.  All drawing is wrapped so a
failure here can never break a normal plot.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib as mpl
import numpy as np


from .debug_config import resolve_debug_config as _debug_config
from .layout_runtime import is_colorbar_ax


def _shown(cfg) -> bool:
    """Whether a JSON-declared annotation element is switched on.

    Absent means on, so a card written before an element existed keeps drawing
    it. The switch is a veto, not a command: the structural conditions in
    :func:`_draw` (which axes is primary, which is a colorbar, whether an axes
    has a frame) still decide whether the element applies at all.
    """
    if not isinstance(cfg, Mapping):
        return bool(cfg)
    return bool(cfg.get("show", True))


def _text(template, values, fig=None) -> str:
    """Render a JSON printf template, falling back to a readable string.

    Cards are not schema-validated, so a template with the wrong number of
    conversions would otherwise raise inside the overlay and -- because
    :func:`draw_design_reference` swallows everything -- silently erase the
    whole annotation layer instead of just this one label.
    """
    try:
        return str(template) % values
    except (TypeError, ValueError) as exc:
        logger = getattr(fig, "logger", None)
        warn = getattr(logger, "warning", None)
        if callable(warn):
            try:
                warn(f"Debug: bad template {template!r} ({exc}); using raw values.")
            except Exception:
                pass
        return str(values)


def _free_column(x0, placed, step):
    """First free slot for a vertical marker, starting at ``x0``.

    Two markers closer than ``step`` overlap once their rotated labels are
    drawn, so a column that lands on top of one already placed walks outward
    -- inward first, then out -- until it finds room on the page.
    """
    for k in range(9):
        for candidate in (x0,) if k == 0 else (x0 - k * step, x0 + k * step):
            if 0.0 <= candidate <= 1.0 and all(
                abs(candidate - p) >= step for p in placed
            ):
                return candidate
    return x0


def _label_side(value) -> str:
    """Which side of a vertical dimension line its label sits on."""
    side = str(value).lower()
    return side if side in {"left", "right"} else "left"


def _raw(ax):
    """Return the underlying matplotlib Axes for an adapter or raw Axes."""
    return getattr(ax, "ax", ax)


def _position(ax):
    try:
        bb = _raw(ax).get_position()
        return float(bb.x0), float(bb.y0), float(bb.width), float(bb.height)
    except Exception:
        return None


def _preview_colorbar(fig, name, cfg):
    """Paint an empty colorbar axes with the colormap its card would use.

    ``Figure._finalize_axc`` returns early when no layer fed the bar, which is
    always the case for a pure layout reference (``layers: []``).  The result
    is a blank box exactly where the reader wants to judge the bar's width and
    height, so fill it here.  A bar a layer really did feed keeps its result:
    this only ever touches ``_cb['used'] is False``.
    """
    axc = fig.axes.get(name)
    if axc is None:
        return
    if dict(getattr(axc, "_cb", None) or {}).get("used"):
        return

    from .colorbar_runtime import axc_color_config, axc_is_horizontal

    # Lightweight wrappers used by design tooling may expose only ``fig`` and
    # ``axes``. An absent frame means there is no colorbar override, not that
    # the rest of the debug overlay should be abandoned halfway through.
    frame = getattr(fig, "frame", {})
    cmap = axc_color_config(frame, name).get("cmap") or cfg["fallback_cmap"]
    is_h = axc_is_horizontal(frame, name)
    ramp = np.linspace(0.0, 1.0, int(cfg["samples"])).reshape(-1, 1)
    if is_h:
        ramp = ramp.reshape(1, -1)

    raw = _raw(axc)
    raw.imshow(
        ramp,
        cmap=cmap,
        extent=(*raw.get_xlim(), *raw.get_ylim()),
        **cfg["imshow"],
    )

    # ``_finalize_axc`` returns on ``_cb['used'] is False`` -- before it reaches
    # ``minorticks_on`` and ``_apply_axc_tick_config``.  So an unfed colorbar
    # keeps matplotlib's default ticks: both sides, pointing out, full-size
    # labels, no minor locator.  The reference is meant to show the tick
    # treatment the card asks for, so run the same two steps here.
    from matplotlib.ticker import AutoMinorLocator

    axis = raw.xaxis if is_h else raw.yaxis
    axis.set_minor_locator(AutoMinorLocator())
    apply = getattr(fig, "_apply_axc_tick_config", None)
    if callable(apply):
        apply(name, axc)


def _axis_info_lines(name, pos, w_cm, h_cm, *, detail_cfg, fig=None):
    """Return the three-line layout entry used in the information panel."""
    l, b, w, h = pos
    return (
        name,
        _text(detail_cfg["rect_template"], (l, b, w, h), fig),
        _text(detail_cfg["size_template"], (w * w_cm, h * h_cm), fig),
    )


def draw_design_reference(fig) -> None:
    """Draw the dimension overlay onto ``fig`` (a JarvisPLOT Figure wrapper)."""
    try:
        _draw(fig)
    except Exception as exc:  # never break a real plot because of the overlay
        logger = getattr(fig, "logger", None)
        if logger is not None:
            try:
                logger.debug(f"design-reference overlay skipped: {exc}")
            except Exception:
                pass


def _draw(fig) -> None:
    if hasattr(fig, 'forest_layout'):
        from .forest_debug import draw_forest_reference
        draw_forest_reference(fig, _debug_config(fig)['forest_grid'])
        return
    if getattr(fig, '_pie_input', None) is not None:
        from .pie_debug import draw_pie_reference
        draw_pie_reference(fig, _debug_config(fig)['pie_grid'])
        return
    F = fig.fig
    w_in, h_in = (float(v) for v in F.get_size_inches())
    debug = _debug_config(fig)
    figure_cfg = debug["figure"]
    axes_cfg = debug["axes"]
    dimension_cfg = debug["dimension"]
    numbered_cfg = debug["numbered_axes"]
    panel_cfg = debug["panel"]
    margins_cfg = debug["margins"]
    colorbar_cfg = debug["colorbar_gap"]
    units_cfg = debug["units"]
    pt_per_inch = float(units_cfg["pt_per_inch"])
    cm_per_inch = float(units_cfg["cm_per_inch"])
    w_cm, h_cm = w_in * cm_per_inch, h_in * cm_per_inch

    ov = F.add_axes([0.0, 0.0, 1.0, 1.0], **debug["overlay"]["add_axes"])
    ov.set_xlim(0.0, 1.0)
    ov.set_ylim(0.0, 1.0)
    ov.set_axis_off()
    ov.patch.set_alpha(0.0)

    def dim(x0, y0, x1, y1, text, *, vertical=False, line_offset=0.0,
            vertical_label_side="right"):
        """Draw a dimension line offset from the measured edge.

        Labels sit just beside the line instead of being centered on top of
        the arrow, so the dimension line remains visible.
        """
        if vertical:
            x0 += line_offset
            x1 += line_offset
        else:
            y0 += line_offset
            y1 += line_offset

        # Add perpendicular terminal bars to make the measured endpoints
        # explicit.  Short gaps use inward-pointing arrows whose tails extend
        # outside the measured interval, matching ``->|  |<-``.
        cap_style = dimension_cfg["cap"]["plot"]
        cap_half_pt = float(dimension_cfg["cap_half_pt"])
        if vertical:
            cap_half = cap_half_pt / (w_in * pt_per_inch)
            ov.plot([x0 - cap_half, x0 + cap_half], [y0, y0], **cap_style)
            ov.plot([x1 - cap_half, x1 + cap_half], [y1, y1], **cap_style)
            span = abs(y1 - y0)
            span_pt = span * h_in * pt_per_inch
            arrow_unit = float(dimension_cfg["narrow_length_pt"]) / (h_in * pt_per_inch)
        else:
            cap_half = cap_half_pt / (h_in * pt_per_inch)
            ov.plot([x0, x0], [y0 - cap_half, y0 + cap_half], **cap_style)
            ov.plot([x1, x1], [y1 - cap_half, y1 + cap_half], **cap_style)
            span = abs(x1 - x0)
            span_pt = span * w_in * pt_per_inch
            arrow_unit = float(dimension_cfg["narrow_length_pt"]) / (w_in * pt_per_inch)

        narrow_scale = min(
            float(dimension_cfg["narrow_scale_max"]),
            max(
                float(dimension_cfg["narrow_scale_min"]),
                span_pt * float(dimension_cfg["narrow_scale_factor"]),
            ),
        )

        def edge_safe_tail(value, endpoint):
            """Do not let an outside tail extend past the page edge."""
            if endpoint <= 0.0:
                return max(value, 0.0)
            if endpoint >= 1.0:
                return min(value, 1.0)
            return value

        if span_pt < float(dimension_cfg["narrow_threshold_pt"]):
            # Put the arrow tips exactly on the endpoint bars while extending
            # their line segments outward beyond those bars.  The arrowhead is
            # the one kwarg the card cannot fix: it scales with the span.
            narrow = dict(dimension_cfg["narrow_arrow"]["annotate"])
            narrow["arrowprops"] = {
                **narrow.get("arrowprops", {}),
                "mutation_scale": narrow_scale,
            }
            outside_len = arrow_unit
            if vertical:
                direction = 1.0 if y1 >= y0 else -1.0
                tail0 = edge_safe_tail(y0 - direction * outside_len, y0)
                tail1 = edge_safe_tail(y1 + direction * outside_len, y1)
                ov.annotate("", xy=(x0, y0), xytext=(x0, tail0), **narrow)
                ov.annotate("", xy=(x1, y1), xytext=(x1, tail1), **narrow)
            else:
                direction = 1.0 if x1 >= x0 else -1.0
                tail0 = edge_safe_tail(x0 - direction * outside_len, x0)
                tail1 = edge_safe_tail(x1 + direction * outside_len, x1)
                ov.annotate("", xy=(x0, y0), xytext=(tail0, y0), **narrow)
                ov.annotate("", xy=(x1, y1), xytext=(tail1, y1), **narrow)
        else:
            ov.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                **dimension_cfg["wide_arrow"]["annotate"],
            )
        label_gap = float(dimension_cfg["label_gap"])
        if vertical:
            if vertical_label_side == "left":
                label_x = (x0 + x1) / 2.0 - label_gap
                label_style = dimension_cfg["vlabel_left"]["text"]
            else:
                label_x = (x0 + x1) / 2.0 + label_gap
                label_style = dimension_cfg["vlabel_right"]["text"]
            ov.text(label_x, (y0 + y1) / 2.0, text, **label_style)
        else:
            ov.text(
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0 - label_gap,
                text,
                **dimension_cfg["hlabel"]["text"],
            )

    # figure border + size caption
    border_cfg = figure_cfg["border"]
    if _shown(border_cfg):
        ov.add_patch(mpl.patches.Rectangle((0, 0), 1, 1, **border_cfg["Rectangle"]))

    caption_cfg = figure_cfg["caption"]
    if _shown(caption_cfg):
        ov.text(
            float(caption_cfg["x"]),
            float(caption_cfg["y"]),
            _text(caption_cfg["template"], (w_cm, h_cm), fig),
            **caption_cfg["text"],
        )

    # What the size was solved *from*, on the cards that solve it.  Sits under
    # the caption because it is the same subject: the caption is the answer,
    # this is the working.  The lines are written by whoever ran the solve --
    # nothing here computes them, and a card that solves nothing has none.
    solved_cfg = debug["solved"]
    solved_lines = [str(line) for line in (solved_cfg.get("lines") or ())]
    if _shown(solved_cfg) and solved_lines:
        ov.text(
            float(solved_cfg["x"]),
            float(solved_cfg["y"]),
            "\n".join(solved_lines),
            **solved_cfg["text"],
        )

    # total figure height marker on the far left
    height_cfg = figure_cfg["height_marker"]
    if _shown(height_cfg):
        height_marker_x = float(height_cfg["x"])
        dim(height_marker_x, 0.0, height_marker_x, 1.0,
            _text(height_cfg["template"], h_cm, fig), vertical=True)

    # Resolve positions once.  ``fig.axes`` is the Jarvis-PLOT named-axis
    # mapping, not matplotlib's list of raw axes (which also gains ``ov``).
    axis_positions = []
    for name, ax in fig.axes.items():
        pos = _position(ax)
        if pos is not None:
            axis_positions.append((name, pos))

    # Pick the primary axes to fully dimension and to host the ordered info
    # panel.  The fallback keeps debug rendering useful for unusual cards that
    # do not define the conventional ``ax``/``ax0`` names.
    primary = next(
        (n for n in debug["primary_order"] if any(name == n for name, _ in axis_positions)),
        axis_positions[0][0] if axis_positions else None,
    )
    positions_by_name = dict(axis_positions)
    primary_pos = positions_by_name.get(primary) if primary else None
    corner_gap = float(dimension_cfg["corner_gap"])

    # Every axes gets its top/bottom margins against its own right border,
    # bar the ones ``margins.exclude`` names.  Numbered axes are a stack that
    # ends at one x, so they keep the single staggered column below; the rest
    # claim a column here, in card order,
    # each stepping clear of the markers already claimed -- including the
    # figure height marker, which a corner axes like axlogo lands on.
    margin_step = float(margins_cfg["marker_step"])
    margin_side = _label_side(margins_cfg["label_side"])
    margin_exclude = {str(n) for n in margins_cfg["exclude"]}
    margin_columns = {}
    _claimed = []
    if _shown(figure_cfg["height_marker"]):
        _claimed.append(float(figure_cfg["height_marker"]["x"]))
    for _name, (_l, _b, _w, _h) in axis_positions:
        if _name in margin_exclude:
            continue
        if _name.startswith("ax") and _name[2:].isdigit():
            continue
        _x = _free_column(_l + _w - corner_gap, _claimed, margin_step)
        _claimed.append(_x)
        margin_columns[_name] = _x

    for name, pos in axis_positions:
        l, b, w, h = pos

        # Outline only, so the real plot underneath keeps its true colors.
        # Axes without a real frame (for example axlogo) get a design-coloured
        # outline; framed axes retain the ordinary reference outline.
        raw_axis = _raw(fig.axes[name])
        get_frame_on = getattr(raw_axis, "get_frame_on", None)
        frame_on = bool(get_frame_on()) if callable(get_frame_on) else True
        outline_cfg = axes_cfg["outline"]["framed" if frame_on else "frameless"]
        if _shown(axes_cfg["outline"]):
            ov.add_patch(
                mpl.patches.Rectangle((l, b), w, h, **outline_cfg["Rectangle"])
            )

        if not frame_on and _shown(axes_cfg["corner_ticks"]):
            # Only frameless axes get the hash-like endpoint treatment.
            # Framed axes already have their own complete border.
            tick_style = axes_cfg["corner_ticks"]["plot"]
            extension = min(
                float(axes_cfg["frameless_extension_max"]),
                max(
                    float(axes_cfg["frameless_extension_min"]),
                    float(axes_cfg["frameless_extension_factor"])
                    * min(w, h),
                ),
            )
            for xa, xb, y in (
                (l - extension, l, b),
                (l + w, l + w + extension, b),
                (l - extension, l, b + h),
                (l + w, l + w + extension, b + h),
            ):
                ov.plot([xa, xb], [y, y], **tick_style)
            for ya, yb, x in (
                (b - extension, b, l),
                (b + h, b + h + extension, l),
                (b - extension, b, l + w),
                (b + h, b + h + extension, l + w),
            ):
                ov.plot([x, x], [ya, yb], **tick_style)

        yt = b + h
        if name == primary and name not in margin_exclude and _shown(margins_cfg["left"]):
            # The horizontal inset is measured along the top edge, left of the
            # axes, and lands on the left spine just below the corner.
            dim(0.0, yt, l, yt,
                _text(margins_cfg["template"], l * w_cm, fig),
                line_offset=-corner_gap)

        if name in margin_columns:
            # Ride this axes' right border, just inside it -- mirroring where
            # ``left`` sits on the top edge.  A zero-width gap has nothing to
            # dimension; drawing it would leave two arrowheads on one point.
            margin_x = margin_columns[name]
            if _shown(margins_cfg["top"]) and yt < 1.0:
                dim(
                    margin_x, yt, margin_x, 1.0,
                    _text(margins_cfg["template"], (1.0 - yt) * h_cm, fig),
                    vertical=True,
                    vertical_label_side=margin_side,
                )
            if _shown(margins_cfg["bottom"]) and b > 0.0:
                dim(
                    margin_x, 0.0, margin_x, b,
                    _text(margins_cfg["template"], b * h_cm, fig),
                    vertical=True,
                    vertical_label_side=margin_side,
                )

        if is_colorbar_ax(name) and _shown(debug["colorbar_preview"]):
            _preview_colorbar(fig, name, debug["colorbar_preview"])

        if is_colorbar_ax(name) and primary_pos is not None:
            # gap between the primary axes' right edge and this colorbar's left edge
            pl, pb, pw, ph = primary_pos
            ygap = b + h / 2.0
            if l > pl + pw and _shown(colorbar_cfg):
                dim(
                    pl + pw,
                    ygap,
                    l,
                    ygap,
                    _text(colorbar_cfg["template"], (l - (pl + pw)) * w_cm, fig),
                    line_offset=float(dimension_cfg["colorbar_line_offset"]),
                )

    # Numbered subplot axes use the same top/bottom-to-figure-edge distances
    # as the primary ax0 marker.  Put ax0 at the rightmost column, then
    # stagger ax1, ax2, ... to the left so these labels stay clear of the
    # axes-layout information card.
    numbered_axes = sorted(
        (
            int(name[2:]),
            name,
            positions_by_name[name],
        )
        for name, _ in axis_positions
        if name.startswith("ax") and name[2:].isdigit()
    )
    if primary_pos is not None and numbered_axes and _shown(numbered_cfg):
        right_edge = float(numbered_cfg["right_edge"])
        marker_step = float(numbered_cfg["marker_step"])
        base_marker_x = right_edge - corner_gap
        label_side = _label_side(numbered_cfg["label_side"])
        for number, _name, pos in numbered_axes:
            _left, bottom, _width, height = pos
            marker_x = base_marker_x - number * marker_step
            if _shown(numbered_cfg["bottom"]):
                dim(
                    marker_x, 0.0, marker_x, bottom,
                    _text(numbered_cfg["template"], bottom * h_cm, fig),
                    vertical=True,
                    vertical_label_side=label_side,
                )
            if _shown(numbered_cfg["top"]):
                dim(
                    marker_x, bottom + height, marker_x, 1.0,
                    _text(numbered_cfg["template"], (1.0 - bottom - height) * h_cm, fig),
                    vertical=True,
                    vertical_label_side=label_side,
                )

    # Put every axes' identifying information in the main plotting area.  The
    # primary axis is listed first, followed by the remaining axes in the
    # style-card order, so the panel is deterministic and easy to scan.
    if primary_pos is not None and _shown(panel_cfg):
        pl, pb, pw, ph = primary_pos
        header_cfg = panel_cfg["header"]
        name_cfg = panel_cfg["name"]
        detail_cfg = panel_cfg["detail"]
        ordered_names = [primary] + [
            name for name, _ in axis_positions if name != primary
        ]
        header = str(header_cfg["label"])
        entries = [
            _axis_info_lines(
                name, positions_by_name[name], w_cm, h_cm,
                detail_cfg=detail_cfg,
                fig=fig,
            )
            for name in ordered_names
        ]

        pad_x = min(
            float(panel_cfg["pad_x_max"]),
            max(float(panel_cfg["pad_x_min"]), pw * float(panel_cfg["pad_x_factor"])),
        )
        pad_y = min(
            float(panel_cfg["pad_y_max"]),
            max(float(panel_cfg["pad_y_min"]), ph * float(panel_cfg["pad_y_factor"])),
        )
        panel_x = pl + pad_x
        panel_y = pb + ph - pad_y

        # One type scale on every figure.  The panel used to shrink its text
        # to fit the axes, so the same numbers came out at a different size on
        # each card and the short ones were unreadable.  The sizes are now
        # used as written and the box is measured from its content, which is
        # free to run past the axes it is anchored in.
        header_size = float(header_cfg["size"])
        name_size = float(name_cfg["size"])
        detail_size = float(detail_cfg["size"])
        entry_gap = float(panel_cfg["entry_gap"])
        header_leading = float(header_cfg["leading"])
        name_leading = float(name_cfg["leading"])
        detail_leading = float(detail_cfg["leading"])
        max_detail_chars = max(
            len(line)
            for entry in entries
            for line in entry[1:]
        )
        content_h_pt = (
            header_size * header_leading
            + len(entries)
            * (
                name_size * name_leading
                + float(panel_cfg["detail_lines_per_entry"])
                * detail_size
                * detail_leading
            )
            + max(0, len(entries) - 1) * entry_gap
        )
        content_w_pt = (
            float(panel_cfg["char_width_factor"]) * detail_size * max_detail_chars
        )
        inset_x = float(panel_cfg["text_inset_x"])
        inset_y = float(panel_cfg["text_inset_y"])
        figure_height_pt = h_in * pt_per_inch
        panel_w = content_w_pt / (w_in * pt_per_inch) + 2.0 * inset_x
        panel_h = content_h_pt / figure_height_pt + 2.0 * inset_y

        ov.add_patch(
            mpl.patches.FancyBboxPatch(
                (panel_x, panel_y - panel_h),
                panel_w,
                panel_h,
                **panel_cfg["box"]["FancyBboxPatch"],
            )
        )
        text_x = panel_x + inset_x
        cursor_y = panel_y - inset_y

        def panel_text(text, size, style):
            ov.text(text_x, cursor_y, text, fontsize=size, **style)

        panel_text(header, header_size, header_cfg["text"])
        cursor_y -= header_size * header_leading / figure_height_pt
        for index, (name, rect_line, size_line) in enumerate(entries):
            panel_text(name, name_size, name_cfg["text"])
            cursor_y -= name_size * name_leading / figure_height_pt
            panel_text(rect_line, detail_size, detail_cfg["text"])
            cursor_y -= detail_size * detail_leading / figure_height_pt
            panel_text(size_line, detail_size, detail_cfg["text"])
            cursor_y -= detail_size * detail_leading / figure_height_pt
            if index < len(entries) - 1:
                cursor_y -= entry_gap / figure_height_pt


# --------------------------------------------------------------------------- #
# Ternary design reference
# --------------------------------------------------------------------------- #


def draw_ternary_reference(fig, tick_anchors) -> None:
    """Mark the ternary tick anchors and draw leaders out to the axis labels.

    Called from the ``axtri`` setter, *during* axes construction rather than
    from the post-render overlay pass. That placement is deliberate: these
    artists sit underneath the data layers, and moving them to the overlay
    would silently put them on top.

    ``tick_anchors`` is the ``(x, y)`` pairs the caller already computed for the
    bottom / right / left tick labels.
    """
    try:
        _draw_ternary(fig, tick_anchors)
    except Exception as exc:  # never break a real plot because of the overlay
        logger = getattr(fig, "logger", None)
        if logger is not None:
            try:
                logger.debug(f"ternary design reference skipped: {exc}")
            except Exception:
                pass


#: Each leader runs from the opposite vertex, through the midpoint of the edge
#: it labels, out to the label anchor. The first two points are pure triangle
#: geometry; the third comes from the style card.
_TERNARY_LEADERS = {
    "right": ((0.0, 0.0), (0.75, 0.5)),
    "bottom": ((0.5, 1.0), (0.5, 0.0)),
    "left": ((1.0, 0.0), (0.25, 0.5)),
}


def _draw_ternary(fig, tick_anchors) -> None:
    cfg = _debug_config(fig).get("ternary", {})
    axtri = fig.axtri

    anchors_cfg = cfg.get("tick_anchors", {})
    if _shown(anchors_cfg):
        style = anchors_cfg.get("scatter", {})
        for xs, ys in tick_anchors:
            axtri.scatter(x=xs, y=ys, **style)

    leaders_cfg = cfg.get("label_leaders", {})
    if not _shown(leaders_cfg):
        return
    style = leaders_cfg.get("plot", {})
    labels = (fig.frame.get("axtri", {}) or {}).get("labels", {}) or {}
    for side, ((x0, y0), (x1, y1)) in _TERNARY_LEADERS.items():
        spec = labels.get(f"{side}style") or {}
        try:
            x2, y2 = float(spec["x"]), float(spec["y"])
        except (KeyError, TypeError, ValueError):
            continue
        axtri.plot(x=[x0, x1, x2], y=[y0, y1, y2], **style)
