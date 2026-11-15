"""Web rectangular geometry, shared X axes, and rounded columns."""

from math import ceil

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.container import BarContainer
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Affine2D

from ..web_style import CSS_DPI, WEB_RIGHT_AXIS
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
    radius = style.pop('radius_px', 0)
    if fig._web_right:
        row_ids = _sorted_style(style, row_ids)
    if radius and name == 'pcolormesh':
        method = ax.pcolor
    artist = _call_with_layer_clip(ax, clip_path, method, **style)
    if name == 'imshow':
        artist.set_cmap(artist.get_cmap().with_extremes(bad=(0, 0, 0, 0)))
        colorbar = fig.axes.get(layer.get('colorbar', 'axc'))
        if colorbar is not None and hasattr(colorbar, '_cb'):
            state = colorbar._cb
            state.update(mappable=artist, used=True, vmin=artist.norm.vmin,
                         vmax=artist.norm.vmax, norm=artist.norm, cmap=artist.cmap)
    if isinstance(artist, BarContainer):
        for patch in artist.patches:
            fig._web_bars.append((ax.ax, patch, radius))
    if radius and name in ('pcolor', 'pcolormesh') and not isinstance(artist, list):
        fig._web_cells.append((artist, radius))
    if fig._web_marks is not None:
        from .web_interaction import mark_records

        fig._web_marks.extend(mark_records(ax.ax, layer, style, row_ids, artist, df))
    return artist


def _apply_ticks(fig, name, direction):
    axis = fig.axes[name]
    ticks = fig.frame.get(name, {}).get('ticks', {}).get(direction, {})
    if name == WEB_RIGHT_AXIS:
        fig._apply_manual_ticks(axis, direction, ticks)
    if 'format' in ticks:
        target = axis.xaxis if direction == 'x' else axis.yaxis
        fmt = ticks['format']
        target.set_major_formatter(FuncFormatter(lambda value, _: fmt.format(x=value)))
    if direction == 'y' and name != 'axc' and fig._web_grid == 'beefcot' and fig._geometry['columns'] == 12:
        axis.tick_params(axis='y', which='both', direction='in', pad=12)
    apply_tick_label_props(fig, axis, direction, ticks)


def _renderer(figure):
    width, height = figure.bbox.size
    renderer = RendererAgg(ceil(width), ceil(height), figure.dpi)
    figure.draw(renderer)
    return renderer


def _fit_labels(fig):
    figure = fig.fig
    ax = fig.ax.ax
    width, height = figure.get_size_inches() * CSS_DPI
    px_per_display = CSS_DPI / figure.dpi
    right = fig.axes.get(WEB_RIGHT_AXIS)
    colorbar = fig.axes.get('axc')
    ax.xaxis.labelpad = max(ax.xaxis.labelpad, 6)
    renderer = _renderer(figure)
    left, bottom, plot_width, plot_height = np.asarray(ax.get_position().bounds) * (width, height, width, height)
    right_margin = width - left - plot_width
    x_box = ax.xaxis.get_tightbbox(renderer)
    below = (ax.bbox.ymin - x_box.ymin) * px_per_display + 8 if x_box is not None else 8
    new_bottom = max(bottom, ceil(below))
    if fig._geometry['columns'] < 12 or fig._web_grid != 'beefcot':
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
    new_height = height + (new_bottom - bottom)
    figure.set_size_inches(width / CSS_DPI, new_height / CSS_DPI, forward=False)
    ax.set_position([left / width, new_bottom / new_height,
                     (width - left - right_margin) / width, plot_height / new_height])
    if colorbar is not None:
        colorbar.set_position([(width - right_margin + 16) / width, new_bottom / new_height,
                               12 / width, plot_height / new_height])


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


def _round_bars(fig):
    bars = fig._web_bars
    lower_edges, upper_edges = set(), set()
    for ax, patch, _ in bars:
        x, y = patch.get_xy()
        width, height = patch.get_width(), patch.get_height()
        if patch.get_visible() and width and height:
            lo, hi = sorted((y, y + height))
            lower_edges.add((ax, x, width, round(lo, 12)))
            upper_edges.add((ax, x, width, round(hi, 12)))
    for ax, patch, radius in bars:
        if not radius or not patch.get_visible():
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
        scale = fig.fig.dpi / CSS_DPI
        path = rounded_rect(*points.ravel(), lower * scale, upper * scale)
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
    for name in ('ax', WEB_RIGHT_AXIS, 'axc'):
        if name in fig.axes:
            for direction in ('x', 'y') if name == 'ax' else ('y',):
                _apply_ticks(fig, name, direction)
    if fig._web_layout:
        _fit_labels(fig)
    _round_bars(fig)
    _round_isolated_cells(fig)
    if fig._web_marks is not None:
        from .web_interaction import rect_interaction

        _renderer(fig.fig)
        fig._interaction_payload = rect_interaction(fig)
