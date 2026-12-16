"""Native wedges and content-sized Swiss-column layout for a pie layer."""
from copy import copy
from itertools import accumulate
from math import atan2, ceil, cos, degrees, hypot, pi, radians, sin

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patheffects import Stroke
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Wedge

from ..font_runtime import pin_figure_fonts
from .ink import align_figure_text
from ..forest_text import wrap_text
from ..pie_contract import load_pie_slices
from ..utils.pathing import resolve_project_path
from ..web_style import CSS_DPI, WEB_VERTICAL_CONTENT, set_web_canvas_height
from .legend_runtime import apply_legend


def draw_wedges(ax, slices, spec, colors, separator_pt, background):
    """Draw clockwise while supplying Wedge's counterclockwise bounds."""
    start_angle, sweep = spec.start_angle, spec.sweep
    ring_width = 1 - spec.inner_radius if spec.inner_radius else None
    if sweep == 360:
        xlim, ylim = (-1, 1), (-1, 1)
    else:
        whole = Wedge((0, 0), 1, start_angle - sweep, start_angle, width=ring_width)
        bounds = whole.get_path().get_extents()
        xlim = _visible_interval(bounds.xmin, bounds.xmax)
        ylim = _visible_interval(bounds.ymin, bounds.ymax)
    ax.set(xlim=xlim, ylim=ylim, aspect='equal')
    ax.set_axis_off()
    angles = [start_angle - sweep * min(fraction, 1) for fraction in accumulate(item.fraction for item in slices)]
    angles[-1] = start_angle - sweep
    patches = []
    for index, (start, end, item) in enumerate(zip([start_angle, *angles], angles, slices)):
        color_index = index % len(colors)
        if sweep == 360 and index == len(slices) - 1 and index > 0 and color_index == 0:
            color_index = 1
        patch = Wedge((0, 0), 1, end, start, width=ring_width,
                      facecolor=item.color or colors[color_index], edgecolor=background, clip_on=False,
                      linewidth=separator_pt if len(slices) > 1 and end < start else 0)
        ax.add_patch(patch)
        patches.append(patch)
    return patches


def _visible_interval(low, high):
    if high - low >= 1e-6:
        return low, high
    midpoint = (low + high) / 2
    return midpoint - 5e-7, midpoint + 5e-7


class _SlicePatch(PathPatch):
    """Keep the original wedge angles. Anchors follow the share, not the fillet."""

    def __init__(self, path, theta1, theta2, **kwargs):
        super().__init__(path, **kwargs)
        self.theta1 = theta1
        self.theta2 = theta2


def _edge(angle, into):
    """Inward normal and outward tangent of one radial cut."""
    return (into * -sin(angle), into * cos(angle)), (cos(angle), sin(angle))


def _dot(left, right):
    return left[0] * right[0] + left[1] * right[1]


def _reach(radius, inset):
    spare = radius * radius - inset * inset
    if spare <= 1e-12:
        return None
    return spare ** 0.5


def _at(normal, tangent, inset, reach):
    return (inset * normal[0] + reach * tangent[0], inset * normal[1] + reach * tangent[1])


def _miter(normal0, normal1, inset):
    det = normal0[0] * normal1[1] - normal0[1] * normal1[0]
    if abs(det) < 1e-12:
        return None
    return (inset * (normal1[1] - normal0[1]) / det, inset * (normal0[0] - normal1[0]) / det)


def _corner(normal, tangent, inset, radius, corner, *, outer):
    """Fillet between an offset cut ``p · normal = inset`` and a centered circle.

    The rim fillet sits inside the circle. The hole fillet sits outside the hole.
    A zero corner returns the sharp intersection instead.
    """
    reach = _reach(radius, inset)
    if reach is None:
        return None
    if corner <= 1e-9:
        point = _at(normal, tangent, inset, reach)
        return None, point, point, reach
    center_radius = radius - corner if outer else radius + corner
    offset = inset + corner
    if center_radius <= offset:
        return None
    along = (center_radius * center_radius - offset * offset) ** 0.5
    center = (along * tangent[0] + offset * normal[0], along * tangent[1] + offset * normal[1])
    center_len = hypot(*center)
    if center_len <= 1e-12:
        return None
    arc = (radius * center[0] / center_len, radius * center[1] / center_len)
    line = (center[0] - corner * normal[0], center[1] - corner * normal[1])
    return center, arc, line, along


def _short_ccw(center, start, end):
    """The fillet turn is the short counterclockwise arc, about a right angle."""
    if center is None:
        return True
    a0 = atan2(start[1] - center[1], start[0] - center[0])
    a1 = atan2(end[1] - center[1], end[0] - center[0])
    sweep = (a1 - a0) % (2 * pi)
    return 1e-5 < sweep < pi


def _on_slice(start_point, end_point, start, end):
    """The counterclockwise arc from start_point to end_point stays inside the slice."""
    sweep = (atan2(end_point[1], end_point[0]) - atan2(start_point[1], start_point[0])) % (2 * pi)
    span = end - start
    if sweep <= 1e-5 or sweep > span + 1e-4:
        return False
    mid = atan2(start_point[1], start_point[0]) + sweep / 2
    return (mid - start) % (2 * pi) <= span + 1e-4


def _arc_strip(center, radius, start, sweep):
    arc = Path.arc(degrees(start), degrees(start + sweep))
    verts = [(center[0] + radius * x, center[1] + radius * y) for x, y in arc.vertices]
    return verts, list(arc.codes)


def _reverse_strip(verts, codes):
    groups = []
    cursor = verts[0]
    index = 1
    while index < len(verts):
        if codes[index] == Path.LINETO:
            groups.append((cursor, None, None, verts[index]))
            cursor = verts[index]
            index += 1
            continue
        groups.append((cursor, verts[index], verts[index + 1], verts[index + 2]))
        cursor = verts[index + 2]
        index += 3
    out_verts = [groups[-1][3]]
    out_codes = [Path.MOVETO]
    for start, control1, control2, end in reversed(groups):
        if control1 is None:
            out_verts.append(start)
            out_codes.append(Path.LINETO)
        else:
            out_verts.extend((control2, control1, start))
            out_codes.extend((Path.CURVE4, Path.CURVE4, Path.CURVE4))
    return out_verts, out_codes


def _extend(verts, codes, extra_verts, extra_codes):
    if not extra_verts:
        return
    if not verts:
        verts.extend(extra_verts)
        codes.extend(extra_codes)
        return
    begin = 1 if hypot(extra_verts[0][0] - verts[-1][0], extra_verts[0][1] - verts[-1][1]) < 1e-6 else 0
    if begin == 0:
        verts.append(extra_verts[0])
        codes.append(Path.LINETO)
        begin = 1
    verts.extend(extra_verts[begin:])
    codes.extend(extra_codes[begin:])


def _append_arc(verts, codes, center, start_point, end_point, *, ccw):
    start = atan2(start_point[1] - center[1], start_point[0] - center[0])
    end = atan2(end_point[1] - center[1], end_point[0] - center[0])
    radius = hypot(start_point[0] - center[0], start_point[1] - center[1])
    if ccw:
        sweep = (end - start) % (2 * pi)
        if sweep < 1e-8:
            return
        extra_verts, extra_codes = _arc_strip(center, radius, start, sweep)
    else:
        sweep = (start - end) % (2 * pi)
        if sweep < 1e-8:
            return
        extra_verts, extra_codes = _reverse_strip(*_arc_strip(center, radius, end, sweep))
    _extend(verts, codes, extra_verts, extra_codes)


def _line(verts, codes, point):
    if not verts:
        verts.append(point)
        codes.append(Path.MOVETO)
        return
    if hypot(point[0] - verts[-1][0], point[1] - verts[-1][1]) < 1e-6:
        return
    verts.append(point)
    codes.append(Path.LINETO)


def _wedge_path(start, end, outer, inner):
    wedge = Wedge((0, 0), outer, degrees(start), degrees(end),
                  width=(outer - inner) if inner else None)
    return wedge.get_path()


def _slice_corners(start, end, outer, inner, inset, corner):
    """Corners of one slice after every edge moves inward by `inset`.

    The result is None when the block is too narrow to keep that border.
    A solid slice wider than half a turn meets itself on an arc of radius
    `inset` around the origin; a narrower one meets on a tip.
    """
    span = end - start
    if span <= 1e-8 or span >= 2 * pi - 1e-8:
        return None
    radius_out = outer - inset
    normal0, tangent0 = _edge(start, 1)
    normal1, tangent1 = _edge(end, -1)
    if _reach(radius_out, inset) is None:
        return None
    tip = _miter(normal0, normal1, inset)
    tip_reach = None
    if tip is not None:
        tip_reach = _dot((tip[0] - inset * normal0[0], tip[1] - inset * normal0[1]), tangent0)
    hole = inner > 0
    if hole:
        radius_in = inner + inset
        if radius_in >= radius_out or _reach(radius_in, inset) is None:
            return None
        inner_reach = _reach(radius_in, inset)
        outer_reach = _reach(radius_out, inset)
        if tip_reach is not None and inner_reach < tip_reach < outer_reach:
            return None
    elif tip_reach is not None and tip_reach >= _reach(radius_out, inset):
        return None

    start_outer = _corner(normal0, tangent0, inset, radius_out, corner, outer=True)
    end_outer = _corner(normal1, tangent1, inset, radius_out, corner, outer=True)
    if start_outer is None or end_outer is None:
        return None
    if not _short_ccw(start_outer[0], start_outer[2], start_outer[1]):
        return None
    if not _short_ccw(end_outer[0], end_outer[1], end_outer[2]):
        return None
    if not _on_slice(start_outer[1], end_outer[1], start, end):
        return None
    shape = {'start_outer': start_outer, 'end_outer': end_outer}
    if hole:
        start_inner = _corner(normal0, tangent0, inset, radius_in, corner, outer=False)
        end_inner = _corner(normal1, tangent1, inset, radius_in, corner, outer=False)
        if start_inner is None or end_inner is None:
            return None
        if start_outer[3] <= start_inner[3] + 1e-6 or end_outer[3] <= end_inner[3] + 1e-6:
            return None
        if not _short_ccw(end_inner[0], end_inner[2], end_inner[1]):
            return None
        if not _short_ccw(start_inner[0], start_inner[1], start_inner[2]):
            return None
        if not _on_slice(start_inner[1], end_inner[1], start, end):
            return None
        shape.update(start_inner=start_inner, end_inner=end_inner, join='ring')
        return shape
    if tip_reach is not None and tip_reach > 1e-9:
        end_reach = _dot((tip[0] - inset * normal1[0], tip[1] - inset * normal1[1]), tangent1)
        if end_reach <= 1e-9:
            return None
        if start_outer[3] <= tip_reach + 1e-6 or end_outer[3] <= end_reach + 1e-6:
            return None
        shape.update(join='tip', tip=tip)
        return shape
    if inset <= 1e-9:
        shape.update(join='tip', tip=(0.0, 0.0))
        return shape
    if tip is None:
        shape.update(join='chord')
        return shape
    if start_outer[3] <= 1e-6 or end_outer[3] <= 1e-6:
        return None
    shape.update(join='reflex', feet=(_at(normal1, tangent1, inset, 0.0), _at(normal0, tangent0, inset, 0.0)))
    return shape


def _fit_corner(start, end, outer, inner, inset, corner):
    if _slice_corners(start, end, outer, inner, inset, 0.0) is None:
        return None
    if corner <= 1e-9 or _slice_corners(start, end, outer, inner, inset, corner) is not None:
        return max(corner, 0.0)
    low = 0.0
    limit = corner
    for _ in range(24):
        mid = (low + limit) / 2
        if _slice_corners(start, end, outer, inner, inset, mid) is not None:
            low = mid
        else:
            limit = mid
    return low


def _inset_path(shape):
    verts, codes = [], []
    start_outer = shape['start_outer']
    end_outer = shape['end_outer']
    _line(verts, codes, start_outer[2])
    if start_outer[0] is not None:
        _append_arc(verts, codes, start_outer[0], start_outer[2], start_outer[1], ccw=True)
    _append_arc(verts, codes, (0.0, 0.0), start_outer[1], end_outer[1], ccw=True)
    if end_outer[0] is not None:
        _append_arc(verts, codes, end_outer[0], end_outer[1], end_outer[2], ccw=True)
    if 'start_inner' in shape:
        end_inner = shape['end_inner']
        start_inner = shape['start_inner']
        _line(verts, codes, end_inner[2])
        if end_inner[0] is not None:
            _append_arc(verts, codes, end_inner[0], end_inner[2], end_inner[1], ccw=True)
        _append_arc(verts, codes, (0.0, 0.0), end_inner[1], start_inner[1], ccw=False)
        if start_inner[0] is not None:
            _append_arc(verts, codes, start_inner[0], start_inner[1], start_inner[2], ccw=True)
    elif shape['join'] == 'tip':
        _line(verts, codes, shape['tip'])
    elif shape['join'] == 'reflex':
        foot_end, foot_start = shape['feet']
        _line(verts, codes, foot_end)
        _append_arc(verts, codes, (0.0, 0.0), foot_end, foot_start, ccw=False)
    _line(verts, codes, start_outer[2])
    verts.append((0.0, 0.0))
    codes.append(Path.CLOSEPOLY)
    return Path(verts, codes)


def sector_path(start, end, outer, inner, corner, inset=0.0):
    """Slice from `start` to `end` radians, counterclockwise.

    `inset` moves the whole border inward by one distance, so a seam between
    two slices stays the same width along every edge. None means the inset
    does not fit and the caller should keep the true wedge.
    """
    if inset <= 1e-9 and corner <= 1e-9:
        return _wedge_path(start, end, outer, inner)
    fitted = _fit_corner(start, end, outer, inner, inset, corner)
    if fitted is None:
        return None if inset > 1e-9 else _wedge_path(start, end, outer, inner)
    if fitted <= 1e-9 and inset <= 1e-9:
        return _wedge_path(start, end, outer, inner)
    return _inset_path(_slice_corners(start, end, outer, inner, inset, fitted))


def round_web_slices(figure, ax, patches, spec, pie_style):
    """Inset each web slice evenly and round the corners of that smaller block."""
    gap_px = float(pie_style.get('slice_gap_px') or 0)
    corner_px = float(pie_style.get('corner_radius_px') or 0)
    if gap_px <= 0 and corner_px <= 0:
        return patches
    if len(patches) == 1 and abs(spec.sweep - 360) <= 1e-9:
        return patches
    position = ax.get_position()
    px_per_data = position.width * figure.get_figwidth() * figure.dpi / ax.viewLim.width
    if px_per_data <= 0:
        return patches
    # Half the seam on each block, so shared edges stand slice_gap_px apart.
    inset = gap_px / px_per_data / 2
    corner = corner_px / px_per_data
    rounded = []
    for patch in patches:
        start = radians(patch.theta1)
        end = radians(patch.theta2)
        if end < start:
            end += 2 * pi
        path = sector_path(start, end, 1, spec.inner_radius, corner, inset)
        # A share thinner than the seam keeps its true wedge. The legend and
        # the hit region still name the row; only the gap is omitted.
        if path is None:
            path = _wedge_path(start, end, 1, spec.inner_radius)
        artist = _SlicePatch(path, patch.theta1, patch.theta2, facecolor=patch.get_facecolor(),
                             edgecolor='none', linewidth=0, clip_on=False, zorder=patch.get_zorder())
        ax.add_patch(artist)
        rounded.append(artist)
    for patch in patches:
        patch.remove()
    return rounded


def slice_anchor(patch, inner_radius):
    angle = radians((patch.theta1 + patch.theta2) / 2)
    radius = (1 + inner_radius) / 2
    return radius * cos(angle), radius * sin(angle)


def split_long_lines(lines, renderer, font, width_px):
    """Wrap unbroken labels, including CJK text, to the available web width."""
    for line in lines:
        part = ''
        for character in line:
            candidate = part + character
            advance, _, _ = renderer.get_text_width_height_descent(candidate, font, ismath=False)
            if part and advance > width_px:
                yield part
                part = character
            else:
                part = candidate
        yield part


def render_pie(fig, spec):
    layout = fig._geometry
    pie_style = layout.get('pie', layout)
    base_dir = resolve_project_path((fig.config.get('project') or {}).get('workdir') or '.', fig._yaml_dir)
    slices = load_pie_slices(spec, base_dir=base_dir)
    canvas = fig.fig
    patches = fig.ax.pie(slices, spec, layout['colors'], pie_style['separator_pt'], canvas.get_facecolor())
    ax = fig.ax.ax
    title = fig._layout_title
    if title is not None:
        title.set(transform=canvas.transFigure, ha='left', va='top', clip_on=False)

    legend = None
    settings = fig.frame['ax']['legend']
    if spec.labels == 'legend' and 'ax' not in fig._legend_disabled_axes:
        settings = {**settings, 'enabled': True, 'loc': 'upper left', 'bbox_to_anchor': (0, 0),
                    'ncols': 1, 'borderaxespad': 0, 'borderpad': 0, 'frameon': False}
        entries = [{'legend': {'object': f'row_{item.row}', 'label': item.legend_label}} for item in slices]
        handles = {f'@layer:{index}': patch for index, patch in enumerate(patches)}
        legend = apply_legend(ax, settings, handles, base_dir=fig._yaml_dir, layer_specs=entries)

    labels = legend.get_texts() if legend is not None else []
    texts = [title, *labels] if title is not None else labels
    for text in texts:
        text.set(parse_math=False, usetex=False)
    pin_figure_fonts(canvas)
    align_figure_text(canvas)
    place_pie(canvas, ax, title, legend, layout, spec.context)
    from .axis_titles import fit_axis_headings

    fit_axis_headings(fig)
    if 'width_px' in layout:
        patches = round_web_slices(canvas, ax, patches, spec, pie_style)
    anchors = [slice_anchor(patch, spec.inner_radius) for patch in patches]
    if spec.labels == 'inside':
        draw_inside_labels(canvas, ax, slices, patches, anchors, settings, label_box=spec.label_box,
                           label_overflow=spec.label_overflow)
    if spec.interaction:
        from .interaction import pie_interaction

        fig._interaction_payload = pie_interaction(fig.name, canvas, ax, spec.series, slices, patches, anchors)
    fig.ax.status = 'drawn'


def place_pie(figure, ax, title, legend, layout, context):
    """Measure actual title and legend artists before allocating physical slots."""
    renderer = RendererAgg(int(figure.bbox.width), int(figure.bbox.height), figure.dpi)
    mm_per_px = 25.4 / figure.dpi
    web = 'width_px' in layout
    compact = web and layout.get('vertical_fit') == WEB_VERTICAL_CONTENT
    if web:
        mm_per_css_px = 25.4 / CSS_DPI
        width = layout['width_px'] * mm_per_css_px
        height = layout['height_px'] * mm_per_css_px
        margin = layout['pie']['inset_px'] * mm_per_css_px
        title_gap = layout['pie']['title_gap_px'] * mm_per_css_px
        legend_gap = layout['pie']['legend_gap_px'] * mm_per_css_px
    else:
        width = layout['width_mm']
        margin = layout['margin_mm']
        title_gap = layout['title_gap_mm']
        legend_gap = layout['legend_gap_mm']
    content_width = width - 2 * margin
    xspan, yspan = ax.viewLim.width, ax.viewLim.height

    def fit(text, available):
        bounds = text.get_window_extent(renderer)
        if bounds.width * mm_per_px <= available:
            return bounds
        prop = text.get_fontproperties()
        lines = wrap_text(text.get_text(), prop.get_size_in_points(), prop.get_family()[0],
                          prop.get_weight(), available, prop=prop)
        if web:
            lines = split_long_lines(lines, renderer, prop, available / mm_per_px)
        text.set_text('\n'.join(lines))
        bounds = text.get_window_extent(renderer)
        if bounds.width * mm_per_px > available:
            raise ValueError(f'{context}: {text.get_text()!r} needs {bounds.width * mm_per_px:.2f} mm, '
                             f'only {available:.2f} mm fits in the pie column')
        return bounds

    title_height = 0
    if title is not None:
        title_height = fit(title, content_width).height * mm_per_px
    legend_height = 0
    legend_width = 0
    side_gap = 0
    if legend is not None:
        labels = legend.get_texts()
        original = [label.get_text() for label in labels]

        def fit_legend(budget):
            extent = legend.get_window_extent(renderer)
            widest = max(text.get_window_extent(renderer).width for text in labels)
            available = budget - (extent.width - widest) * mm_per_px
            for text in labels:
                fit(text, available)
            return legend.get_window_extent(renderer)

        side = web and layout['columns'] >= 6
        bounds = fit_legend(content_width * 0.43 if side else content_width)
        if side and bounds.height * mm_per_px <= height - 2 * margin - title_height - title_gap:
            side_gap = layout['appearance']['pie_legend_gap_px'] * mm_per_css_px
        elif side:
            for label, text in zip(labels, original):
                label.set_text(text)
            bounds = fit_legend(content_width)
        if bounds.width * mm_per_px > content_width + mm_per_px / 2:
            raise ValueError(f'{context}: legend needs {bounds.width * mm_per_px:.2f} mm, '
                             f'only {content_width:.2f} mm fits in the pie column')
        legend_height = bounds.height * mm_per_px
        legend_width = bounds.width * mm_per_px

    foot = max(margin, 16 * mm_per_css_px) if compact else margin
    bottom = foot + (legend_height + legend_gap if legend is not None and not side_gap else 0)
    top = margin + (title_height + title_gap if title is not None else 0)
    if compact:
        side_width = legend_width + side_gap if side_gap else 0
        scale = min((content_width - side_width) / xspan, (height - 2 * margin) / yspan)
        block_height = max(scale * yspan, legend_height if side_gap else 0)
        height_px = ceil((top + block_height + bottom) / mm_per_css_px)
        height = height_px * mm_per_css_px
        set_web_canvas_height(figure, height_px)
        available_height = height - bottom - top
        chart_bottom = bottom + (available_height - scale * yspan) / 2
    elif web:
        available_height = height - bottom - top
        if available_height <= 0:
            raise ValueError(f'{context}: title and legend leave no room for the pie; use a taller web size or hide labels')
        side_width = legend_width + side_gap if side_gap else 0
        scale = min((content_width - side_width) / 2, available_height / yspan)
        chart_bottom = bottom + (available_height - scale * yspan) / 2
    else:
        scale = content_width * layout['diameter_columns'] / layout['grid_columns'] / 2
        chart_bottom = bottom
        height = bottom + scale * yspan + top
        figure.set_size_inches(width / 25.4, height / 25.4, forward=False)
    chart_width, chart_height = scale * xspan, scale * yspan
    chart_left = (width - chart_width - (legend_width + side_gap if side_gap else 0)) / 2
    ax.set_position((chart_left / width, chart_bottom / height,
                     chart_width / width, chart_height / height))
    if title is not None:
        title.set_position((margin / width, 1 - margin / height))
    if legend is not None:
        legend_x = chart_left + chart_width + side_gap if side_gap else margin
        legend_y = (bottom + (available_height + legend_height) / 2
                    if side_gap else foot + legend_height)
        legend.set_bbox_to_anchor((legend_x / width, legend_y / height),
                                  transform=figure.transFigure)

    circle = ax.get_window_extent(renderer)
    for name, artist, low, high in (
        ('title', title, circle.ymax, figure.bbox.ymax),
        ('legend', legend, 0, figure.bbox.ymax if side_gap else circle.ymin),
    ):
        if artist is None:
            continue
        bounds = artist.get_window_extent(renderer)
        if (bounds.xmin < -0.5 or bounds.xmax > figure.bbox.xmax + 0.5
                or bounds.ymin < low - 0.5 or bounds.ymax > high + 0.5):
            raise ValueError(f'{context}: the rendered {name} exceeds its physical slot')


def inside_label_color(facecolor, background):
    """Choose the higher contrast of black and white against the visible fill."""
    *rgb, alpha = facecolor
    displayed = [channel * alpha + base * (1 - alpha) for channel, base in zip(rgb, background[:3])]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
              for channel in displayed]
    luminance = sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    return 'black' if luminance >= (1.05 * 0.05) ** 0.5 - 0.05 else 'white'


def _keep_label_on_canvas(text, item, renderer):
    """Fit to the canvas only, keeping the slice midpoint as the preferred anchor."""
    pad = renderer.points_to_pixels(1)
    canvas = text.get_figure().bbox.padded(-pad)
    bounds = text.get_window_extent(renderer).padded(pad)
    if canvas.contains(*bounds.min) and canvas.contains(*bounds.max):
        return
    x, y = text.get_transform().transform(text.get_position())
    centered_width = 2 * min(x - canvas.xmin, canvas.xmax - x)
    width = max(canvas.width / 2, centered_width)
    if bounds.width > width:
        prop = text.get_fontproperties()
        budget = width - 2 * pad
        lines = wrap_text(item.label, prop.get_size_in_points(), prop.get_family()[0], prop.get_weight(),
                          budget * 25.4 / renderer.dpi, prop=prop)
        text.set_text('\n'.join([*split_long_lines(lines, renderer, prop, budget), item.percent]))
        bounds = text.get_window_extent(renderer).padded(pad)
    dx = max(0, canvas.xmin - bounds.xmin) - max(0, bounds.xmax - canvas.xmax)
    dy = max(0, canvas.ymin - bounds.ymin) - max(0, bounds.ymax - canvas.ymax)
    text.set_position(text.get_transform().inverted().transform((x + dx, y + dy)))


def draw_inside_labels(figure, ax, slices, patches, anchors, settings, *, label_box, label_overflow):
    """Draw readable labels at the slice midpoints, with optional sector containment."""
    from matplotlib.font_manager import FontProperties

    settings = settings if isinstance(settings, dict) else {}
    font = dict(settings.get('prop') or {})
    font.setdefault('size', settings.get('fontsize', 5))
    renderer = RendererAgg(int(figure.bbox.width), int(figure.bbox.height), figure.dpi)
    texts = []
    for item, patch, anchor in zip(slices, patches, anchors):
        if patch.theta1 == patch.theta2 and label_overflow == 'hide':
            continue
        background = figure.get_facecolor()
        appearance = ({'bbox': {'facecolor': background, 'edgecolor': 'none', 'pad': 1}}
                      if label_box else {'color': inside_label_color(patch.get_facecolor(), background)})
        text = ax.text(*anchor, f'{item.label}\n{item.percent}', ha='center', va='center',
                       fontproperties=FontProperties(**font), parse_math=False, usetex=False, **appearance)
        texts.append((text, item, patch))
    pin_figure_fonts(figure)
    align_figure_text(figure)
    for text, item, patch in texts:
        if label_overflow == 'show':
            _keep_label_on_canvas(text, item, renderer)
        bounds = text.get_window_extent(renderer).padded(figure.dpi / 72)
        probes = [(x, y) for x in (bounds.xmin, (bounds.xmin + bounds.xmax) / 2, bounds.xmax)
                  for y in (bounds.ymin, (bounds.ymin + bounds.ymax) / 2, bounds.ymax)]
        path = patch.get_path().transformed(patch.get_transform())
        if path.contains_points(probes).all():
            continue
        if label_overflow == 'hide':
            text.remove()
        elif not label_box:
            # Keep the native text above the contour so SVG backends still export the label as text.
            outline = copy(text)
            contrast = '#202823' if text.get_color() == 'white' else '#ffffff'
            outline.set_path_effects([Stroke(linewidth=1.4, foreground=contrast, alpha=0.85)])
            outline.set_zorder(text.get_zorder() - 0.1)
            ax.add_artist(outline)
