"""Web rectangular geometry, shared X axes, and rounded columns."""

from collections import defaultdict
from math import ceil

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Affine2D, ScaledTranslation

from ..web_style import CSS_DPI, WEB_CONTENT_TOP_PX, WEB_HOST_GRIDS, WEB_RIGHT_AXIS, WEB_VERTICAL_CONTENT, set_web_canvas_height
from .adapters_rect import StdAxesAdapter
from .layout_runtime import apply_tick_label_props


def setup_right_axis(fig):
    primary = fig.ax.ax
    right = primary.twinx()
    for name, spine in right.spines.items():
        spine.set_visible(name == 'right')
    primary.spines['right'].set_visible(False)
    config = fig.frame[WEB_RIGHT_AXIS]
    color = config.get('spines', {}).get('color', primary.spines['left'].get_edgecolor())
    right.spines['right'].set_color(color)
    styles = fig.frame['ax']
    ticks = config.get('ticks', {})
    for which in ('both', 'major', 'minor'):
        options = {**styles.get('ticks', {}).get(which, {}), **ticks.get(which, {})}
        options.update(axis='y', which=which, left=False, right=True, labelleft=False, labelright=True)
        right.tick_params(**options)
    labels = config.get('labels', {})
    options = {**styles.get('labels', {}).get('ylabel', {}), **labels.get('ylabel', {})}
    right.set_ylabel(labels.get('y', ''), **options)
    colors = fig._geometry['colors']
    right.set_prop_cycle(color=colors[2:] + colors[:2])
    if 'ylim' in config:
        right.set_ylim(config['ylim'])
    adapter = StdAxesAdapter(right)
    adapter._type = 'rect'
    adapter.layers = []
    adapter.status = 'configured'
    fig.axes[WEB_RIGHT_AXIS] = adapter


def overlay_right_layer(primary, artists):
    """Keep Matplotlib's right data transform while sharing one paint order."""
    if isinstance(artists, (list, tuple)):
        for artist in artists:
            overlay_right_layer(primary, artist)
    elif artists is not None:
        artists.axes.autoscale_view()
        artists.remove()
        primary.add_artist(artists)
        if artists.get_clip_on():
            artists.set_clip_path(primary.patch)


def _sorted_style(style, ids):
    x = np.asarray(style['x'])
    if x.ndim != 1:
        return ids
    order = np.argsort(x, kind='stable')
    for key in ('x', 'y', 'height', 'width', 'bottom', 'color', 'facecolor', 'edgecolor'):
        value = style.get(key)
        if isinstance(value, (list, np.ndarray)) and np.ndim(value) and len(value) == len(order):
            style[key] = np.asarray(value)[order]
    return np.asarray(ids)[order] if ids is not None else None


def draw_web_mark(fig, ax, layer, method, style, df, clip_path):
    from .layer_runtime import _call_with_layer_clip

    name = layer['method'].lower()
    row_ids = style.pop('id', None)
    radius = style.pop('radius_px', 5 if name == 'bar' else 0)
    segment_gap = style.pop('segment_gap_px', 0)
    if name == 'plot':
        style.setdefault('linewidth', 1.9)
        style.setdefault('solid_capstyle', 'round')
    if fig._web_right:
        row_ids = _sorted_style(style, row_ids)
    if name == 'imshow' and fig._geometry.get('vertical_fit') == WEB_VERTICAL_CONTENT:
        style.setdefault('aspect', ax.get_aspect())
    if radius and name == 'pcolormesh':
        method = ax.pcolor
    artist = _call_with_layer_clip(ax, clip_path, method, **style)
    if name == 'hist' and fig._web_grid in WEB_HOST_GRIDS:
        from .web_ticks import record_histogram

        record_histogram(fig, ax, layer, style, artist)
    if name == 'plot' and getattr(fig, '_web_preset', None) == 'diagnostic':
        for direction in ('x', 'y'):
            for line in artist:
                values = np.asarray((line.get_xdata if direction == 'x' else line.get_ydata)(orig=False))
                if values.size > 1 and np.isfinite(values).all() and np.ptp(values) == 0:
                    fig._web_tick_anchors.setdefault((layer['layer_spec']['axes'], direction), []).append(float(values[0]))
    if name == 'imshow':
        artist.set_cmap(artist.get_cmap().with_extremes(bad=(0, 0, 0, 0)))
        colorbar = fig.axes.get(layer.get('colorbar', 'axc'))
        if colorbar is not None and hasattr(colorbar, '_cb'):
            state = colorbar._cb
            state.update(mappable=artist, used=True, vmin=artist.norm.vmin,
                         vmax=artist.norm.vmax, norm=artist.norm, cmap=artist.cmap)
    if isinstance(artist, BarContainer):
        for patch in artist.patches:
            fig._web_bars.append((ax.ax, patch, radius, segment_gap))
    if radius and name in ('pcolor', 'pcolormesh') and not isinstance(artist, list):
        fig._web_cells.append((artist, radius))
    if fig._web_marks is not None:
        from .web_interaction import mark_records

        fig._web_marks.extend(mark_records(ax.ax, layer, style, row_ids, artist, df))
    return artist


def _apply_ticks(fig, name, direction):
    from matplotlib.category import StrCategoryFormatter, UnitData

    if fig._web_grid in WEB_HOST_GRIDS and name != 'axc':
        from .web_ticks import prepare_axis

        prepare_axis(fig, name, direction)
        return
    axis = fig.axes[name]
    ticks = fig.frame.get(name, {}).get('ticks', {}).get(direction, {})
    target = axis.xaxis if direction == 'x' else axis.yaxis
    if (fig._web_grid == 'beefcot_report' and direction == 'x'
            and isinstance(target.get_units(), UnitData)
            and ticks.get('positions', ticks.get('pos')) is None):
        # Generic numeric tick finalization precedes the Web layout. Restore
        # Matplotlib's own categorical locator/formatter before measuring labels.
        native = target.get_converter().axisinfo(target.get_units(), target)
        target.set_major_locator(native.majloc)
        target.set_major_formatter(native.majfmt)
    if name == WEB_RIGHT_AXIS:
        fig._apply_manual_ticks(axis, direction, ticks)
    if 'format' in ticks:
        target = axis.xaxis if direction == 'x' else axis.yaxis
        fmt = ticks['format']
        target.set_major_formatter(FuncFormatter(lambda value, _: fmt.format(x=value)))
    target = axis.xaxis if direction == 'x' else axis.yaxis
    scale = axis.get_xscale() if direction == 'x' else axis.get_yscale()
    categorical = direction == 'x' and isinstance(target.get_major_formatter(), StrCategoryFormatter)
    if (name != 'axc' and scale == 'linear' and ticks.get('positions', ticks.get('pos')) is None
            and not (fig._web_grid == 'beefcot_report' and categorical)):
        bins = 5 if direction == 'y' else max(2, min(7, fig._geometry['width_px'] // 105))
        target.set_major_locator(MaxNLocator(nbins=bins))
    if direction == 'y' and name != 'axc' and fig._web_grid in WEB_HOST_GRIDS and fig._geometry['columns'] == 12:
        axis.tick_params(axis='y', which='both', direction='in', pad=12)
    apply_tick_label_props(fig, axis, direction, ticks)


def _renderer(figure):
    width, height = figure.bbox.size
    renderer = RendererAgg(ceil(width), ceil(height), figure.dpi)
    figure.draw(renderer)
    return renderer


def _style_panel_axes(fig):
    ax = fig.ax.ax
    for name in ('left', 'right', 'top'):
        ax.spines[name].set_visible(False)
    ax.spines['bottom'].set_linewidth(0.75)
    right = fig.axes.get(WEB_RIGHT_AXIS)
    if right is not None and not fig.frame[WEB_RIGHT_AXIS].get('spines'):
        right.spines['right'].set_visible(False)
    image_layers = {'imshow', 'pcolor', 'pcolormesh'}
    if not fig.frame['ax'].get('grid') and not any(
        layer['method'] in image_layers for _, layer in fig._render_queue
    ):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=fig._geometry['appearance']['grid'], linewidth=0.65)
        if ax.get_ylim()[0] < 0 < ax.get_ylim()[1]:
            ax.axhline(0, color=fig._geometry['appearance']['baseline'], linewidth=0.75, zorder=0.7)


def _fit_text(text, renderer, budget, scale):
    """Wrap to the measured horizontal allowance in CSS pixels."""
    from ..forest_text import wrap_text
    from .pie_runtime import split_long_lines

    extent = text.get_window_extent(renderer)
    if extent.width * scale <= budget:
        return extent.size * scale
    prop = text.get_fontproperties()
    lines = wrap_text(text.get_text(), prop.get_size_in_points(), prop.get_family()[0],
                      prop.get_weight(), budget * 25.4 / CSS_DPI, prop=prop)
    text.set_text('\n'.join(split_long_lines(lines, renderer, prop, budget / scale)))
    return text.get_window_extent(renderer).size * scale


def _place_header(fig, renderer, width, height, plot_right):
    """Align a chart's title and legend on one line whenever they fit."""
    figure = fig.fig
    title = fig._layout_title
    legend = fig.ax.ax.get_legend() if fig._web_header_legend else None
    if title is None and legend is None:
        return 0

    scale = CSS_DPI / figure.dpi
    inset = fig._geometry['header']['inset']
    gap = fig._geometry['appearance']['header_gap_px']
    chart_right = fig._geometry.get('right_legend', {}).get('chart_x_px', [0, width])[1]
    content = chart_right - 2 * inset

    title_width = title_height = legend_height = 0
    if title is not None:
        title_width, title_height = _fit_text(title, renderer, content, scale)
        alignment = title.get_ha()
        x = {'left': inset, 'center': chart_right / 2, 'right': chart_right - inset}[alignment]
        title.set(transform=figure.transFigure, x=x / width, y=1 - inset / height, va='top', clip_on=False)
    if legend is not None:
        options = {**fig.frame['ax']['legend'], 'enabled': True}
        budget = plot_right - inset
        entries = len(legend.get_texts())
        if fig._web_header_auto_columns and entries > 1 and entries != options.get('ncols'):
            legend = fig._apply_legend_on_axes('ax', fig.ax, {**options, 'ncols': entries})
            if legend.get_window_extent(renderer).width * scale > budget:
                legend = fig._apply_legend_on_axes('ax', fig.ax, options)
        legend_width, legend_height = legend.get_window_extent(renderer).size * scale
        if legend_width > budget:
            if options.get('ncols', 1) > 1:
                legend = fig._apply_legend_on_axes('ax', fig.ax, {**options, 'enabled': True, 'ncols': 1})
            labels = legend.get_texts()
            legend_width = legend.get_window_extent(renderer).width * scale
            widest = max(label.get_window_extent(renderer).width * scale for label in labels)
            label_budget = budget - (legend_width - widest)
            for label in labels:
                _fit_text(label, renderer, label_budget, scale)
            legend_width, legend_height = legend.get_window_extent(renderer).size * scale
        # A legend key identifies the series even when the data bubbles are large.
        marker_limit = (legend.get_texts()[0].get_fontsize() * 0.8) ** 2
        for handle in legend.legend_handles:
            if isinstance(handle, PathCollection):
                handle.set_sizes(np.minimum(handle.get_sizes(), marker_limit))
        shared = (title is not None and title.get_ha() == 'left' and
                  title_width + gap + legend_width <= budget)
        guide_y = inset
        legend.set_loc('upper right')
        if shared:
            guide_y += max(0, (title_height - legend_height) / 2)
        elif title is not None:
            guide_y += title_height + gap / 2
        legend.set_bbox_to_anchor((plot_right / width, 1 - guide_y / height), transform=figure.transFigure)
    else:
        guide_y = 0
    return ceil(max(inset + title_height, guide_y + legend_height) + gap)


def _measure_right_legend(fig, renderer, panel):
    legend = fig.ax.ax.get_legend()
    if legend is None:
        return None, 0
    scale = CSS_DPI / fig.fig.dpi
    left, right = panel['legend_x_px']
    labels = legend.get_texts()
    widest = max(label.get_window_extent(renderer).width for label in labels)
    handle_width = (legend.get_window_extent(renderer).width - widest) * scale
    budget = right - left - handle_width - 8
    if budget < 16:
        raise ValueError(f"figure {fig.name!r}: the legend key leaves no room for text in the right column")
    for label in labels:
        _fit_text(label, renderer, budget, scale)

    from matplotlib.markers import MarkerStyle

    dot = MarkerStyle('o')
    path = dot.get_path().transformed(dot.get_transform())
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_paths([path])
            handle.set_sizes([(7 * 72 / CSS_DPI) ** 2])
    legend.set_gid('web-right-legend')
    bounds = legend.get_window_extent(renderer)
    if bounds.width * scale > right - left:
        raise ValueError(f"figure {fig.name!r}: legend text exceeds the right column")
    return legend, ceil(bounds.height * scale)


def _fit_right_panel_axes(fig, renderer, chart_right):
    """Keep edge X labels out of the neighboring column without moving ticks."""
    ax = fig.ax.ax
    y_axes = [('ax', ax.yaxis)]
    if WEB_RIGHT_AXIS in fig.axes:
        y_axes.append((WEB_RIGHT_AXIS, fig.axes[WEB_RIGHT_AXIS].yaxis))
    limit = chart_right * fig.fig.dpi / CSS_DPI
    for name, axis in y_axes:
        bounds = axis.get_tightbbox(renderer)
        if bounds is not None and (bounds.xmin < -0.5 or bounds.xmax > limit + 0.5):
            raise ValueError(f"figure {fig.name!r}: {name} Y labels exceed the chart columns; shorten the tick format or label")
    from matplotlib.category import UnitData

    ticks = fig.frame['ax'].get('ticks', {}).get('x', {})
    named = ticks.get('labels', ticks.get('labs')) is not None or isinstance(ax.xaxis.get_units(), UnitData)
    if fig._web_grid in WEB_HOST_GRIDS and not named:
        return  # Keep centered numeric labels on their ticks and preserve the grid columns.
    low, high = sorted(ax.get_xlim())
    for label in ax.get_xticklabels():
        if not low <= label.get_position()[0] <= high:
            continue
        bounds = label.get_window_extent(renderer)
        shift = max(0, -bounds.xmin) - max(0, bounds.xmax - limit)
        if shift:
            label.set_transform(label.get_transform() + ScaledTranslation(
                shift / fig.fig.dpi, 0, fig.fig.dpi_scale_trans))


def _guide_overflow(figure, renderer, axes):
    """Measure vertical guide text that needs extra canvas above or below the plot."""
    scale = CSS_DPI / figure.dpi
    boxes = [ax.yaxis.get_tightbbox(renderer) for ax in axes if ax is not None]
    boxes = [box for box in boxes if box is not None]
    top = max((box.ymax - figure.bbox.ymax for box in boxes), default=-figure.bbox.height)
    bottom = max((-box.ymin for box in boxes), default=-figure.bbox.height)
    return max(0, ceil(top * scale + 8)), max(0, ceil(bottom * scale + 8))


def _fit_category_labels(fig, renderer):
    from matplotlib.category import StrCategoryFormatter

    if fig._web_grid not in WEB_HOST_GRIDS:
        return renderer
    ax = fig.ax.ax
    settings = fig.frame['ax'].get('ticks', {}).get('x', {})
    if 'labelrotation' in settings:
        return renderer
    categorical = isinstance(ax.xaxis.get_major_formatter(), StrCategoryFormatter)
    if not categorical and not {'labels', 'labs'} & settings.keys():
        return renderer
    labels = ax.get_xticklabels()
    if len(labels) < 2 or any(label.get_rotation() for label in labels):
        return renderer
    centers = ax.transData.transform(np.column_stack((ax.get_xticks(), np.zeros(len(labels)))))[:, 0]
    available = min(np.diff(np.sort(centers))) * .9
    if any(label.get_window_extent(renderer).width > available for label in labels):
        ax.tick_params(axis='x', labelrotation=90)
        return _renderer(fig.fig)
    return renderer


def _fit_labels(fig):
    if getattr(fig, '_web_preset', None):
        from .web_preset_runtime import fit_preset

        fit_preset(fig)
        return
    figure = fig.fig
    ax = fig.ax.ax
    width, height = figure.get_size_inches() * CSS_DPI
    px_per_display = CSS_DPI / figure.dpi
    right = fig.axes.get(WEB_RIGHT_AXIS)
    colorbar = fig.axes.get('axc')
    compact = fig._geometry.get('vertical_fit') == WEB_VERTICAL_CONTENT
    ax.xaxis.labelpad = max(ax.xaxis.labelpad, 6)
    renderer = _renderer(figure)
    renderer = _fit_category_labels(fig, renderer)
    left, bottom, plot_width, plot_height = (
        np.asarray(ax.get_position(original=compact).bounds) * (width, height, width, height)
    )
    right_margin = width - left - plot_width
    x_box = ax.xaxis.get_tightbbox(renderer)
    below = (ax.bbox.ymin - x_box.ymin) * px_per_display + 8 if x_box is not None else 8
    new_bottom = max(round(bottom), ceil(below)) if fig._web_layout else round(bottom)
    if compact:
        new_bottom = max(12, ceil(below))
    if fig._web_layout and (fig._geometry['columns'] < 12 or fig._web_grid not in WEB_HOST_GRIDS):
        left_box = ax.yaxis.get_tightbbox(renderer)
        if left_box is not None:
            left = max(left, ceil(left - left_box.xmin * px_per_display + 8))
        guide = right or colorbar
        if guide is not None:
            guide_box = guide.yaxis.get_tightbbox(renderer)
            if guide_box is not None:
                right_margin = max(right_margin, ceil(right_margin + (guide_box.xmax - figure.bbox.xmax) * px_per_display + 8))
    if width - left - right_margin <= 16:
        raise ValueError(f"figure {fig.name!r}: Y ticks and labels leave no room for axes 'ax'")
    panel = fig._geometry.get('right_legend')
    legend, legend_height = _measure_right_legend(fig, renderer, panel) if panel else (None, 0)
    nominal_top = height - bottom - plot_height
    new_height = round(height + (new_bottom - bottom))
    header = _place_header(fig, renderer, width, new_height, width - right_margin)
    if compact:
        top = max(WEB_CONTENT_TOP_PX, header)
        aspect = ax.get_aspect()
        if aspect == 'auto':
            plot_height = max(64, plot_height - max(0, header - nominal_top))
        else:
            # The full card width determines the physical pitch. Keep the limits
            # and let the visible data ratio determine the exact plot height.
            plot_height = (width - left - right_margin) * ax.get_data_ratio() * aspect
        new_height = ceil(new_bottom + top + max(plot_height, legend_height))
        new_bottom = new_height - top - plot_height
        _place_header(fig, renderer, width, new_height, width - right_margin)
        set_web_canvas_height(figure, new_height)
    else:
        top = max(nominal_top, header)
        minimum = max(64, legend_height)
        if new_height < new_bottom + top + minimum:
            new_height = ceil(new_bottom + top + minimum)
            _place_header(fig, renderer, width, new_height, width - right_margin)
        plot_height = new_height - new_bottom - top
        figure.set_size_inches(width / CSS_DPI, new_height / CSS_DPI, forward=False)
    if fig._web_grid == 'beefcot_report':
        top = 8 * ceil(top / 8)
        new_bottom = 8 * ceil(new_bottom / 8)
        if compact and ax.get_aspect() != 'auto':
            new_height = 8 * ceil((top + new_bottom + plot_height) / 8)
            new_bottom = new_height - top - plot_height
        else:
            new_height = 8 * ceil(max(new_height, top + new_bottom + 64) / 8)
            plot_height = new_height - top - new_bottom
        set_web_canvas_height(figure, new_height)
        _place_header(fig, renderer, width, new_height, width - right_margin)

    def place_plot():
        ax.set_position([left / width, new_bottom / new_height,
                         (width - left - right_margin) / width, plot_height / new_height])
        if colorbar is not None:
            colorbar.set_position([(width - right_margin + 16) / width, new_bottom / new_height,
                                   12 / width, plot_height / new_height])

    place_plot()
    if compact:
        if colorbar is not None and plot_height < 110 and not fig._has_manual_ticks('axc', 'y'):
            if colorbar.get_yscale() == 'linear':
                colorbar.yaxis.set_major_locator(MaxNLocator(nbins=max(1, int(plot_height / 26))))
        extra_top, extra_bottom = _guide_overflow(figure, renderer, (ax, right, colorbar))
        if fig._web_grid == 'beefcot_report':
            extra_top, extra_bottom = (8 * ceil(value / 8) for value in (extra_top, extra_bottom))
        if extra_top or extra_bottom:
            top += extra_top
            new_bottom += extra_bottom
            new_height += extra_top + extra_bottom
            set_web_canvas_height(figure, new_height)
            place_plot()
            _place_header(fig, renderer, width, new_height, width - right_margin)
    if panel:
        _fit_right_panel_axes(fig, renderer, panel['chart_x_px'][1])
    if legend is not None:
        legend.set_bbox_to_anchor((panel['legend_x_px'][0] / width, 1 - top / new_height),
                                  transform=figure.transFigure)


def rounded_rect(x0, y0, x1, y1, lower, upper):
    """A rectangle with independent corner radii on the two horizontal ends."""
    left, right = sorted((x0, x1))
    low, high = sorted((y0, y1))
    limit = min((right - left) / 2, (high - low) / (2 if lower and upper else 1))
    a, b = min(lower, limit), min(upper, limit)
    if not (a or b):
        return Path.unit_rectangle().transformed(Affine2D().scale(right - left, high - low).translate(left, low))
    vertices = [(left + a, low), (right - a, low), (right, low), (right, low + a),
                (right, high - b), (right, high), (right - b, high),
                (left + b, high), (left, high), (left, high - b),
                (left, low + a), (left, low), (left + a, low), (left + a, low)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3,
             Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    return Path(vertices, codes)


def _stack_segment_insets(bars, scale):
    """Pair shared edges on each axis and give both segments the same inset."""
    bottoms, tops = defaultdict(list), defaultdict(list)
    for ax, patch, _, gap in bars:
        if (not patch.get_visible() or patch.get_alpha() == 0
                or not patch.get_height() or not patch.get_width()):
            continue
        face = patch.get_fill() and patch.get_facecolor()[-1] > 0
        edge = patch.get_linewidth() > 0 and patch.get_edgecolor()[-1] > 0
        if not (face or edge or patch.get_hatch()):
            continue
        bounds = patch.get_window_extent()
        if not np.isfinite(bounds.extents).all() or bounds.width <= 0 or bounds.height <= 0:
            continue
        # Allow for round-off in cumulative baselines, in display coordinates.
        column = (ax, round(bounds.xmin, 7), round(bounds.xmax, 7))
        record = (patch, gap, bounds.height)
        bottoms[(*column, round(bounds.ymin, 7))].append(record)
        tops[(*column, round(bounds.ymax, 7))].append(record)

    insets = defaultdict(lambda: [0, 0])
    for boundary in bottoms.keys() & tops.keys():
        if len(bottoms[boundary]) != 1 or len(tops[boundary]) != 1:
            continue  # Multiple overlapping bars do not identify one shared seam.
        (above, above_gap, above_height), = bottoms[boundary]
        (below, below_gap, below_height), = tops[boundary]
        requested = max(above_gap, below_gap)
        if above is below or not requested:
            continue
        # Leave at least half of even a short segment when it has two neighbors.
        half_gap = min(requested, min(above_height, below_height) / (2 * scale)) * (scale / 2)
        insets[above][0] = insets[below][1] = half_gap
    return insets


def _round_bars(fig):
    bars = fig._web_bars
    scale = fig.fig.dpi / CSS_DPI
    insets = {}
    if any(gap for _, _, _, gap in bars):
        for ax in {ax for ax, *_ in bars}:
            ax.apply_aspect()
        insets = _stack_segment_insets(bars, scale)
    lower_edges, upper_edges = set(), set()
    for ax, patch, _, _ in bars:
        x, y = patch.get_xy()
        width, height = patch.get_width(), patch.get_height()
        if patch.get_visible() and width and height:
            lo, hi = sorted((y, y + height))
            lower_edges.add((ax, x, width, round(lo, 12)))
            upper_edges.add((ax, x, width, round(hi, 12)))
    for ax, patch, radius, gap in bars:
        if gap and not patch.get_height():
            patch.set_visible(False)
        low_gap, high_gap = insets.get(patch, (0, 0))
        if not patch.get_visible() or not (radius or low_gap or high_gap):
            continue
        x, y = patch.get_xy()
        width, height = patch.get_width(), patch.get_height()
        if not width or not height or not np.isfinite([x, y, width, height]).all():
            continue
        lo, hi = sorted((y, y + height))
        lower = radius if lo != 0 and (ax, x, width, round(lo, 12)) not in upper_edges else 0
        upper = radius if hi != 0 and (ax, x, width, round(hi, 12)) not in lower_edges else 0
        transform = patch.get_data_transform()
        points = transform.transform([(x, lo), (x + width, hi)])
        if points[0, 1] > points[1, 1]:
            lower, upper = upper, lower
        left, right = points[:, 0]
        low, high = sorted(points[:, 1])
        if gap or low_gap:
            lower = radius
        if gap or high_gap:
            upper = radius
        if (low_gap or high_gap) and patch.get_linewidth() and patch.get_edgecolor()[-1] > 0:
            # Reserve space for the painted stroke so it cannot bridge the seam.
            pixels_per_point = fig.fig.dpi / 72
            stroke = min(patch.get_linewidth() * pixels_per_point, (high - low) / 4)
            patch.set_linewidth(stroke / pixels_per_point)
            low_gap += stroke / 2 if low_gap else 0
            high_gap += stroke / 2 if high_gap else 0
        path = rounded_rect(left, low + low_gap, right, high - high_gap, lower * scale, upper * scale)
        # The Rectangle still owns its transform, clipping, legend and paint slot.
        # Replace its unit path only after the axes have their final pixel scale.
        unit_path = path.transformed(patch.get_transform().inverted())
        patch.get_path = lambda path=unit_path: path


def _round_isolated_cells(fig):
    for mesh, radius in fig._web_cells:
        visible = ~np.ma.getmaskarray(np.ma.masked_invalid(mesh.get_array()))
        padded = np.pad(visible, 1)
        neighbors = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
        isolated = (~neighbors)[visible]
        transform = mesh.get_transform()
        inverse = transform.inverted()
        radius *= fig.fig.dpi / CSS_DPI
        paths = []
        for path, is_isolated in zip(mesh.get_paths(), isolated):
            if is_isolated:
                x0, y0, x1, y1 = path.get_extents(transform).extents
                path = rounded_rect(x0, y0, x1, y1, radius, radius).transformed(inverse)
            paths.append(path)
        mesh.set_verts_and_codes([path.vertices for path in paths], [path.codes for path in paths])


def finalize_web_rect(fig):
    _style_panel_axes(fig)
    for name in ('ax', WEB_RIGHT_AXIS, 'axc'):
        if name in fig.axes:
            for direction in ('x', 'y') if name == 'ax' else ('y',):
                _apply_ticks(fig, name, direction)
    measured = fig._web_grid in WEB_HOST_GRIDS
    if measured:
        from .web_ticks import fit_ticks, reserve_x_margins

        fit_ticks(fig, _renderer(fig.fig))
    _fit_labels(fig)
    if measured:
        # Tick widths can change the reserved margins. Resolve that dependency
        # before rounding marks and exporting any interaction coordinates.
        for _ in range(3):
            previous = fig.ax.ax.bbox.bounds
            fit_ticks(fig, _renderer(fig.fig))
            if getattr(fig, '_web_preset', None) != 'hist_cover':
                reserve_x_margins(fig, _renderer(fig.fig))
            _fit_labels(fig)
            if np.allclose(previous, fig.ax.ax.bbox.bounds, atol=.1, rtol=0):
                break
        fit_ticks(fig, _renderer(fig.fig))
    from .axis_titles import fit_axis_headings

    fit_axis_headings(fig)
    _round_bars(fig)
    _round_isolated_cells(fig)
    if fig._web_marks is not None:
        from .web_interaction import rect_interaction

        renderer = _renderer(fig.fig)
        fig._interaction_payload = rect_interaction(fig, renderer)
