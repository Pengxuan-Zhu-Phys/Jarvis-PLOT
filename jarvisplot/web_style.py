"""Size the dashboard style in CSS pixels before handing it to Matplotlib."""

import json
from math import floor, inf, nextafter
from pathlib import Path


CSS_DPI = 96
WEB_VARIANTS = ('1x1', '2x1', '3x1', '4x1', '6x1')
WEB_FAMILIES = tuple(f'web{size}' for size in WEB_VARIANTS)
WEB_PIE_CARDS = ('pie', 'half_pie')
WEB_GRID_PRESETS = ('legacy', 'beefcot', 'beefcot_report')
WEB_HOST_GRIDS = ('beefcot', 'beefcot_report')
WEB_PRESETS = ('diagnostic', 'hist_cover')
WEB_RIGHT_AXIS = 'ax_right'
WEB_RIGHT_LEGEND = 'right_legend'
WEB_VERTICAL_CONTENT = 'content'
WEB_VERTICAL_CARDS = ('rect', 'rectcmap', 'half_pie')
WEB_CONTENT_TOP_PX = 18
WEB_MARK_METHODS = ('bar', 'hist', 'imshow', 'pcolor', 'pcolormesh', 'plot', 'scatter')
WEB_GRID_COLUMNS = (
    '__grid_ix__', '__grid_iy__', '__grid_nx__', '__grid_ny__', '__grid_bin__',
    '__grid_xmin__', '__grid_xmax__', '__grid_ymin__', '__grid_ymax__',
    '__grid_xscale__', '__grid_yscale__', '__grid_objective__',
)


def web_grid_columns(layer):
    return WEB_GRID_COLUMNS if layer.get('method') in ('imshow', 'pcolor', 'pcolormesh') else ()


def is_web_rect_style(style):
    from .Figure.style_runtime import normalize_style_tokens

    tokens = normalize_style_tokens(style)
    return isinstance(tokens, list) and bool(tokens) and tokens[0] in WEB_FAMILIES and (
        len(tokens) == 1 or tokens[1] in ('rect', 'rectcmap')
    )


def web_layer_visible(layer):
    style = layer.get('style')
    return layer.get('enable', True) and (not isinstance(style, dict) or style.get('visible', True))


def web_id_columns(config):
    """Keep direct CSV row IDs lexical, including leading zeroes."""
    sources = {}
    for figure in config.get('Figures') or ():
        if not isinstance(figure, dict) or not figure.get('enable', True) or not is_web_rect_style(figure.get('style')):
            continue
        for layer in figure.get('layers') or ():
            if not isinstance(layer, dict) or layer.get('method') not in WEB_MARK_METHODS:
                continue
            mapping = (layer.get('coordinates') or {}).get('id')
            column = mapping.get('expr') if isinstance(mapping, dict) else None
            if not isinstance(column, str) or not column.isidentifier():
                continue
            for block in layer.get('data') or ():
                if not isinstance(block, dict):
                    continue
                names = block.get('source')
                for name in [names] if isinstance(names, str) else names or ():
                    sources.setdefault(name, set()).add(column)
    return sources


def validate_web_figure(info, family, variant, *, interaction=False):
    """Validate options whose availability depends on the resolved style card."""
    from math import isfinite

    frame = info.get('frame') or {}
    secondary = WEB_RIGHT_AXIS in frame
    web = family in WEB_FAMILIES
    context = f"figure {info.get('name')!r}"
    for name, settings in frame.items():
        if not isinstance(settings, dict):
            continue
        for direction in ('x', 'y'):
            ticks = settings.get('ticks', {}).get(direction, {})
            if 'semantic' in ticks and (not web or variant not in ('rect', 'rectcmap')
                    or info.get('web_grid') not in WEB_HOST_GRIDS
                    or name not in ('ax', WEB_RIGHT_AXIS)
                    or ticks['semantic'] not in ('auto', 'count', 'continuous')):
                raise ValueError(f'{context}: {name}.ticks.{direction}.semantic needs auto, count or continuous on a BeefCOT Web rectangle')
    if 'web_grid' in info and (not web or info['web_grid'] not in WEB_GRID_PRESETS):
        raise ValueError(f'{context}: web_grid must be legacy, beefcot or beefcot_report on a web style card')
    if 'web_preset' in info:
        if info['web_preset'] not in WEB_PRESETS:
            raise ValueError(f'{context}: web_preset must be diagnostic or hist_cover')
        if ((family, variant) != ('web3x1', 'rect') or info.get('web_grid') != 'beefcot_report'
                or info.get('type') or secondary or 'web_layout' in info or 'web_vertical_fit' in info
                or set(frame.get('axes', {})) - {'ax'}
                or frame.get('axes', {}).get('ax', {}).get('aspect', 'auto') != 'auto'
                or frame.get('axes', {}).get('ax', {}).get('box_aspect') is not None
                or frame.get('axes', {}).get('ax', {}).get('adjustable') == 'datalim'):
            raise ValueError(f'{context}: web_preset requires [web3x1, rect], web_grid: beefcot_report and one automatic-aspect ax')
    if 'web_vertical_fit' in info:
        if info['web_vertical_fit'] != WEB_VERTICAL_CONTENT:
            raise ValueError(f'{context}: web_vertical_fit must be {WEB_VERTICAL_CONTENT!r}')
        if not web or variant not in WEB_VERTICAL_CARDS or info.get('web_grid') not in WEB_HOST_GRIDS or info.get('type'):
            raise ValueError(f'{context}: web_vertical_fit: content requires a web rect, rectcmap or half_pie card with web_grid: beefcot or beefcot_report')
        if variant in ('rect', 'rectcmap'):
            axes = frame.get('axes', {})
            ax = axes.get('ax', {})
            if (set(axes) - {'ax', 'axc'} or ax.get('box_aspect') is not None
                    or ax.get('adjustable') == 'datalim'
                    or (secondary and ax.get('aspect', 'auto') != 'auto')):
                raise ValueError(f'{context}: web_vertical_fit requires the card axes and a fixed plot box')
    if 'web_layout' in info:
        if info['web_layout'] != WEB_RIGHT_LEGEND:
            raise ValueError(f'{context}: web_layout must be {WEB_RIGHT_LEGEND!r}')
        if (family, variant) != ('web1x1', 'rect') or info.get('web_grid') not in WEB_HOST_GRIDS or info.get('type'):
            raise ValueError(f'{context}: web_layout: right_legend requires [web1x1, rect] with web_grid: beefcot or beefcot_report')
        axes = frame.get('axes', {})
        if set(axes) - {'ax'} or axes.get('ax', {}).get('aspect', 'auto') != 'auto':
            raise ValueError(f'{context}: web_layout: right_legend requires the fixed rectangular ax plot')
    if info.get('web_grid') in WEB_HOST_GRIDS and (
        'figsize' in frame.get('figure', {}) or 'rect' in frame.get('axes', {}).get('ax', {})
        or 'rect' in frame.get('axes', {}).get('axc', {})
    ):
        raise ValueError(f'{context}: the {info["web_grid"]} preset owns the canvas and axes rectangles')
    if secondary and (not web or variant != 'rect'):
        raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} requires a web rect style')
    if secondary:
        right = frame[WEB_RIGHT_AXIS]
        if not isinstance(right, dict):
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} settings must be a mapping')
        unsupported = set(right) - {'ylim', 'labels', 'ticks', 'spines'}
        if unsupported:
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} does not support {sorted(unsupported)}')
        if set(right.get('ticks', {})) - {'y', 'both', 'major', 'minor'}:
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} owns only Y ticks')
        if set(right.get('labels', {})) - {'y', 'ylabel'}:
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} owns only a Y label')
        axes = frame.get('axes', {})
        if WEB_RIGHT_AXIS in axes or any(name.startswith('axc') for name in axes):
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} needs the shared plot rectangle and its own right margin')
        primary = frame.get('ax', {})
        for axis, settings in (('ax', primary), (WEB_RIGHT_AXIS, right)):
            limits = settings.get('ylim')
            if limits is not None and not (
                isinstance(limits, (tuple, list)) and len(limits) == 2
                and all(isinstance(n, (float, int)) and not isinstance(n, bool) and isfinite(n) for n in limits)
                and limits[0] < limits[1]
            ):
                raise ValueError(f'{context}: axes {axis!r} ylim needs two increasing finite numbers')
        if any(primary.get(key, 'linear') != 'linear' for key in ('xscale', 'yscale')):
            raise ValueError(f'{context}: axes {WEB_RIGHT_AXIS!r} requires linear shared X and primary Y scales')
    for layer in info.get('layers') or ():
        if not isinstance(layer, dict):
            continue
        axis = layer.get('axes')
        method = layer.get('method', 'scatter')
        where = f"{context}, layer {layer.get('name')!r}, axes {axis!r}"
        if 'enable' in layer and (not web or variant not in ('rect', 'rectcmap')):
            raise ValueError(f'{where}: layer enable is available only on web rectangular styles')
        if axis == WEB_RIGHT_AXIS and not secondary:
            raise ValueError(f'{where}: declare frame.{WEB_RIGHT_AXIS} first')
        if secondary and (axis not in ('ax', WEB_RIGHT_AXIS) or method not in ('plot', 'bar')):
            raise ValueError(f'{where}: a dual-axis figure accepts only plot and bar layers on ax and {WEB_RIGHT_AXIS}')
        style = layer.get('style') or {}
        if 'radius_px' in style:
            radius = style['radius_px']
            if (not web or method not in ('bar', 'pcolor', 'pcolormesh') or isinstance(radius, bool)
                    or not isinstance(radius, (int, float)) or not isfinite(radius) or radius < 0):
                raise ValueError(f'{where}: style.radius_px needs a nonnegative number on a web bar or mesh layer')
        if 'segment_gap_px' in style:
            gap = style['segment_gap_px']
            if (not web or variant not in ('rect', 'rectcmap') or method != 'bar'
                    or type(gap) not in (int, float) or (isinstance(gap, float) and not isfinite(gap)) or gap < 0):
                raise ValueError(f'{where}: style.segment_gap_px needs a finite nonnegative CSS pixel value on a web bar layer')
        if 'interaction' in layer and (not web or variant not in ('rect', 'rectcmap') or method not in WEB_MARK_METHODS):
            raise ValueError(f'{where}: layer interaction settings require a supported web rectangular mark')
        if interaction and web and method in WEB_MARK_METHODS:
            unsupported = {'transform', 'clip_path', 'clip_expr', 'clip_where'} & set(style)
            if unsupported:
                raise ValueError(f'{where}: interactive {method} does not support {sorted(unsupported)}')
            if method == 'imshow' and style.get('interpolation', 'nearest') not in ('nearest', 'none'):
                raise ValueError(f'{where}: interactive image cells need nearest or none interpolation')
            if method == 'hist' and style.get('histtype', 'bar') not in ('bar', 'barstacked'):
                raise ValueError(f'{where}: interactive hist requires histtype: bar or barstacked')
        if secondary:
            unsupported = {'transform', 'clip_path', 'clip_expr', 'clip_where', 'xerr', 'yerr'} & (
                set(style) | set(layer.get('coordinates') or {})
            )
            if unsupported:
                raise ValueError(f'{where}: dual-axis {method} does not support {sorted(unsupported)}')
    if web and variant in ('rect', 'rectcmap'):
        for axis, settings in frame.items():
            if not isinstance(settings, dict):
                continue
            for direction in ('x', 'y'):
                ticks = settings.get('ticks', {}).get(direction, {})
                positions = ticks.get('positions', ticks.get('pos'))
                labels = ticks.get('labels', ticks.get('labs'))
                if positions is not None and not (
                    isinstance(positions, (list, tuple)) and
                    all(isinstance(value, (int, float)) and isfinite(value) for value in positions)
                ):
                    raise ValueError(f'{context}: axes {axis!r} {direction} tick positions must be finite numbers')
                if labels is not None and not (
                    isinstance(labels, (tuple, list)) and positions is not None and len(labels) == len(positions)
                ):
                    raise ValueError(f'{context}: axes {axis!r} {direction} tick labels must match the tick positions')
                if 'format' in ticks:
                    try:
                        if not isinstance(ticks['format'], str) or {'labels', 'labs'} & ticks.keys():
                            raise ValueError('format requires a string and no explicit labels')
                        for value in (-10000, 0, 1.25):
                            ticks['format'].format(x=value)
                    except (IndexError, KeyError, AttributeError, ValueError) as exc:
                        raise ValueError(f'{context}: axes {axis!r} invalid {direction} tick format: {exc}') from exc
    return secondary


def apply_web_preset(card, preset):
    """Apply an opt-in screen card before the ordinary grid and YAML merge."""
    if preset is None:
        return
    path = Path(__file__).with_name('cards') / 'web' / 'presets' / f'{preset}.json'
    options = json.loads(path.read_text(encoding='utf-8'))
    card['Geometry'].update(height_px=options['height_px'], axes_insets_px=options['axes_insets_px'],
                            web_preset=preset, preset_options=options)


def apply_web_preset_appearance(frame, style, geometry):
    options = geometry.get('preset_options')
    if options is None:
        return
    axis = frame['ax']
    size = options['text_px'] * 72 / CSS_DPI
    axis['ticks']['both']['labelsize'] = size
    axis['title_params']['fontsize'] = options['title_px'] * 72 / CSS_DPI
    axis['legend']['fontsize'] = size
    for label in axis['labels'].values():
        label['fontsize'] = size
    if geometry['web_preset'] == 'hist_cover':
        appearance = geometry['appearance']
        appearance.update(surface=options['surface'], ink=options['ink'], muted=options['ink'],
                          grid=options['grid'], baseline=options['grid'])
        frame['figure']['facecolor'] = options['surface']
        frame['axes']['ax']['facecolor'] = options['surface']
        axis['ticks']['both'].update(labelcolor=options['ink'], color=options['grid'])
        axis['spines']['color'] = options['grid']
        axis['title_params']['color'] = options['ink']
        for label in axis['labels'].values():
            label['color'] = options['ink']
        axis['labels']['ylabel']['labelpad'] = options['ylabel_pad_px'] * 72 / CSS_DPI
        style.setdefault('hist', {})['color'] = options['bar']
        axis['ticks'].setdefault('y', {})['semantic'] = 'count'


def right_legend_geometry(geometry):
    track = geometry['track_width_px']
    gap = geometry['column_gap_px']
    width = geometry['width_px']
    legend_left = width - (2 * track + gap)
    chart_right = legend_left - gap
    left = track + gap
    return {'chart_x_px': [0, chart_right],
            'legend_x_px': [legend_left, width],
            'plot_x_px': [left, chart_right],
            'dual_y_plot_x_px': [left, chart_right - left],
            'legend_columns': 1}


def set_web_canvas_height(figure, height_px):
    """Resize the fixed-width canvas. Guard integer raster sizes from rounding down."""
    height = nextafter(height_px / CSS_DPI, inf)
    figure.set_size_inches(figure.get_figwidth(), height, forward=False)


def size_web_card(card, preset='legacy', *, right_axis=False, panel_layout=None):
    geometry = card['Geometry']
    columns = geometry['columns']
    height = geometry['height_px']
    page_width = geometry['page_width_px']
    inset = geometry['page_inset_px']
    gap = geometry['column_gap_px']
    tracks = 12
    if preset == 'beefcot':
        inset, gap, tracks = 104, 16, 14
        track_width = 88
    elif preset == 'beefcot_report':
        page_width, inset, gap, tracks, track_width = 1136, 0, 16, 12, 80
        height = ((height + 7) // 8) * 8
        geometry['baseline_px'] = 8
    else:
        track_width = (page_width - 2 * inset - 11 * gap) / tracks
    css_width = columns * track_width + (columns - 1) * gap
    width = floor(css_width + 0.5)
    geometry.update(grid_preset=preset, css_width_px=css_width, width_px=width, height_px=height,
                    page_width_px=page_width,
                    page_inset_px=inset, column_gap_px=gap, page_columns=tracks,
                    track_width_px=track_width)

    # Backend lengths use inches/points. The card and the browser use pixels.
    frame = card['Frame']
    frame['figure'].update(figsize=[width / CSS_DPI, height / CSS_DPI], dpi=CSS_DPI)
    if 'axes_insets_px' in geometry:
        left, bottom, right, top = geometry['axes_insets_px']
        colorbar = 'axc' in frame['axes']
        if preset in WEB_HOST_GRIDS:
            left = track_width + gap if columns == 12 else max(left, 54)
            right = max(right, 16)
            for options in frame['ax']['labels'].values():
                options['fontsize'] = max(options.get('fontsize', 0), 9.75)
        if right_axis or colorbar:
            right = track_width + gap if preset in WEB_HOST_GRIDS and columns == 12 else max(right, 84)
        if panel_layout == WEB_RIGHT_LEGEND:
            panel = geometry['right_legend'] = right_legend_geometry(geometry)
            left, plot_right = panel['dual_y_plot_x_px' if right_axis else 'plot_x_px']
            right = width - plot_right
        geometry['resolved_insets_px'] = [left, bottom, right, top]
        axes = frame['axes']
        axes['ax']['rect'] = [left / width, bottom / height,
                              1 - (left + right) / width, 1 - (bottom + top) / height]
        if colorbar:
            axes['axc']['rect'] = [(width - right + 16) / width, bottom / height,
                                   12 / width, axes['ax']['rect'][3]]
    return card


def apply_web_fonts(frame, families):
    from matplotlib.font_manager import fontManager
    from .fonts import alias_of, match_font

    requested = list(families) if families else ["@sans"]
    concrete = []
    for family in requested:
        if isinstance(family, str) and alias_of(family):
            try:
                family = match_font(family)["family"]
            except ValueError:
                continue
        if family not in concrete:
            concrete.append(family)
    installed = {face.name.casefold() for face in fontManager.ttflist}
    available = [family for family in concrete if family.casefold() in installed]
    axis = frame['ax']
    axis['title_params']['fontfamily'] = available
    if 'ticks' in axis:
        axis['ticks']['both']['labelfontfamily'] = available
    for label in axis.get('labels', {}).values():
        label['fontfamily'] = available
    axis['legend']['prop']['family'] = available
    if 'axc' in frame:
        frame['axc']['ticks']['both']['labelfontfamily'] = available
        frame['axc']['label']['fontfamily'] = available


def apply_web_appearance(frame, geometry):
    """Give Web cards a shared screen palette and a title size for their span."""
    path = Path(__file__).with_name('cards') / 'web' / 'appearance.json'
    appearance = json.loads(path.read_text(encoding='utf-8'))
    header = appearance['header_px'][str(geometry['columns'])]
    geometry['appearance'] = appearance
    geometry['header'] = header
    frame['figure']['facecolor'] = appearance['surface']
    frame['axes']['ax']['facecolor'] = appearance['surface']
    axis = frame['ax']
    point_per_px = 72 / CSS_DPI
    size = appearance['text_px'] * point_per_px
    axis['title_params'].update(fontsize=header['title'] * point_per_px, color=appearance['ink'])
    axis['legend'].update(fontsize=size, labelcolor=appearance['ink'], frameon=False,
                          borderpad=0, borderaxespad=0, handlelength=1.6, handletextpad=0.55,
                          labelspacing=0.55, columnspacing=1.35)
    if 'pie' in geometry:
        geometry['pie'].update(inset_px=header['inset'], title_gap_px=10)
        return

    axis.setdefault('spines', {}).update(color=appearance['baseline'])
    ticks = axis['ticks']['both']
    ticks.update(labelsize=size, labelcolor=appearance['muted'], length=0, pad=7)
    axis['ticks']['minor'] = {'which': 'minor', 'length': 0}
    if geometry['grid_preset'] in WEB_HOST_GRIDS:
        ticks.update(direction='out', length=5 * point_per_px, width=point_per_px,
                     color=appearance['baseline'], pad=4 * point_per_px)
        axis['ticks']['minor'].update(length=2.5 * point_per_px, width=point_per_px,
                                      color=appearance['baseline'])
    for label in axis['labels'].values():
        label.update(fontsize=size, color=appearance['muted'])
    axis['legend']['ncols'] = 2 if geometry['columns'] >= 4 else 1
    if 'axc' in frame:
        ramp = frame['axc']
        ramp['ticks']['both'].update(labelsize=size, labelcolor=appearance['muted'],
                                     color=appearance['baseline'], length=2, pad=4)
        ramp['ticks']['minor'] = {'which': 'minor', 'length': 0}
        ramp['label'].update(fontsize=size, color=appearance['muted'])
