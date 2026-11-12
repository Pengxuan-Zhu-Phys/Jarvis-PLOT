"""Native wedges and content-sized Swiss-column layout for a pie layer."""
from itertools import accumulate
from math import cos, radians, sin

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import Wedge

from ..font_runtime import pin_figure_fonts
from ..forest_text import wrap_text
from ..pie_contract import load_pie_slices
from ..utils.pathing import resolve_project_path
from ..web_style import CSS_DPI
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
    title = next(iter(ax.texts), None)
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
    place_pie(canvas, ax, title, legend, layout, spec.context)
    anchors = [slice_anchor(patch, spec.inner_radius) for patch in patches]
    if spec.labels == 'inside':
        draw_inside_labels(canvas, ax, slices, patches, anchors, settings)
    if spec.interaction:
        from .interaction import pie_interaction

        fig._interaction_payload = pie_interaction(fig.name, canvas, ax, spec.series, slices, patches, anchors)
    fig.ax.status = 'drawn'


def place_pie(figure, ax, title, legend, layout, context):
    """Measure actual title and legend artists before allocating physical slots."""
    renderer = RendererAgg(int(figure.bbox.width), int(figure.bbox.height), figure.dpi)
    mm_per_px = 25.4 / figure.dpi
    web = 'width_px' in layout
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
    if legend is not None:
        labels = legend.get_texts()
        bounds = legend.get_window_extent(renderer)
        widest = max(text.get_window_extent(renderer).width for text in labels)
        available = content_width - (bounds.width - widest) * mm_per_px
        for text in labels:
            fit(text, available)
        bounds = legend.get_window_extent(renderer)
        if bounds.width * mm_per_px > content_width + mm_per_px / 2:
            raise ValueError(f'{context}: legend needs {bounds.width * mm_per_px:.2f} mm, '
                             f'only {content_width:.2f} mm fits in the pie column')
        legend_height = bounds.height * mm_per_px

    bottom = margin + (legend_height + legend_gap if legend is not None else 0)
    top = margin + (title_height + title_gap if title is not None else 0)
    if web:
        available_height = height - bottom - top
        if available_height <= 0:
            raise ValueError(f'{context}: title and legend leave no room for the pie; use a taller web size or hide labels')
        scale = min(content_width / 2, available_height / yspan)
        chart_bottom = bottom + (available_height - scale * yspan) / 2
    else:
        scale = content_width * layout['diameter_columns'] / layout['grid_columns'] / 2
        chart_bottom = bottom
        height = bottom + scale * yspan + top
        figure.set_size_inches(width / 25.4, height / 25.4, forward=False)
    chart_width, chart_height = scale * xspan, scale * yspan
    ax.set_position(((width - chart_width) / (2 * width), chart_bottom / height,
                     chart_width / width, chart_height / height))
    if title is not None:
        title.set_position((margin / width, 1 - margin / height))
    if legend is not None:
        legend.set_bbox_to_anchor((margin / width, (margin + legend_height) / height),
                                  transform=figure.transFigure)

    circle = ax.get_window_extent(renderer)
    for name, artist, low, high in (
        ('title', title, circle.ymax, figure.bbox.ymax),
        ('legend', legend, 0, circle.ymin),
    ):
        if artist is None:
            continue
        bounds = artist.get_window_extent(renderer)
        if (bounds.xmin < -0.5 or bounds.xmax > figure.bbox.xmax + 0.5
                or bounds.ymin < low - 0.5 or bounds.ymax > high + 0.5):
            raise ValueError(f'{context}: the rendered {name} exceeds its physical slot')


def draw_inside_labels(figure, ax, slices, patches, anchors, settings):
    """Keep only labels whose measured box fits in the sector."""
    from matplotlib.font_manager import FontProperties

    settings = settings if isinstance(settings, dict) else {}
    font = dict(settings.get('prop') or {})
    font.setdefault('size', settings.get('fontsize', 5))
    renderer = RendererAgg(int(figure.bbox.width), int(figure.bbox.height), figure.dpi)
    texts = []
    for item, patch, anchor in zip(slices, patches, anchors):
        if patch.theta1 == patch.theta2:
            continue
        text = ax.text(*anchor, f'{item.label}\n{item.percent}', ha='center', va='center',
                       fontproperties=FontProperties(**font), parse_math=False, usetex=False,
                       bbox={'facecolor': figure.get_facecolor(), 'edgecolor': 'none', 'pad': 1})
        texts.append((text, patch))
    pin_figure_fonts(figure)
    for text, patch in texts:
        bounds = text.get_window_extent(renderer).padded(figure.dpi / 72)
        probes = [(x, y) for x in (bounds.xmin, (bounds.xmin + bounds.xmax) / 2, bounds.xmax)
                  for y in (bounds.ymin, (bounds.ymin + bounds.ymax) / 2, bounds.ymax)]
        path = patch.get_path().transformed(patch.get_transform())
        if not path.contains_points(probes).all():
            text.remove()
