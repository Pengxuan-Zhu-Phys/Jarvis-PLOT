"""Map web marks to the SVG viewBox after axes and labels are laid out."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import cycle
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as ArtistPath
from matplotlib.transforms import Affine2D, Bbox

from ..web_style import CSS_DPI, WEB_RIGHT_AXIS
from .interaction import svg_path, svg_view_box


@dataclass
class MarkSeries:
    axes: object
    axis_id: str
    series: str
    kind: str
    id_values: object
    channels: dict
    artist: object
    options: dict
    grid_indices: object = None
    histogram: dict | None = None


def validate_mark_ids(values, count, series, axis_id):
    if values is None:
        return None
    ids = np.asarray(values, dtype=object).reshape(-1)
    context = f"layer {series!r}, axes {axis_id!r}"
    if len(ids) != count:
        raise ValueError(f'{context}: coordinates.id must supply one source ID per row')
    if any(pd.isna(value) or not str(value).strip() for value in ids):
        raise ValueError(f'{context}: coordinates.id contains a missing or empty ID')
    ids = [str(value) for value in ids]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{context}: coordinates.id contains duplicate IDs')
    return ids


def mark_records(axes, layer, style, ids, artist, df):
    kind = layer['method'].lower()
    axis = layer['layer_spec']['axes']
    series = layer.get('series_key', layer['name'])
    options = layer['layer_spec'].get('interaction', {})
    if kind == 'hist':
        return _histogram_records(axes, axis, series, style, artist, options, df)
    grid_indices = None
    keys = {
        'plot': ('x', 'y'), 'scatter': ('x', 'y', 'c', 's'), 'bar': ('x', 'height', 'bottom'),
        'imshow': ('z',), 'pcolor': ('x', 'y', 'z'), 'pcolormesh': ('x', 'y', 'z'),
    }[kind]
    channels = {key: np.atleast_1d(style[key]) for key in keys if key in style}
    count = channels['z'].size if kind == 'imshow' else len(channels['x'])
    ids = validate_mark_ids(ids, count, series, axis)
    if kind == 'plot':
        artist = [line for line in artist if line.get_marker() not in (None, '', ' ', 'None', 'none')]
        if not artist:
            return []
        if len(artist) != 1 or count != artist[0].get_xdata().size:
            raise ValueError(f"layer {series!r}, axes {axis!r}: interaction needs one X/Y row per line marker")
        artist = artist[0]
    if kind in ('imshow', 'pcolor', 'pcolormesh') and df is not None and {'__grid_ix__', '__grid_iy__'} <= set(df):
        grid_indices = list(zip(df['__grid_iy__'], df['__grid_ix__']))
    if kind in ('imshow', 'pcolor', 'pcolormesh') and isinstance(artist, list):
        return []
    return [MarkSeries(axes, axis, series, kind, ids, channels, artist, options, grid_indices)]


def _histogram_records(axes, axis_id, name, style, result, options, frame):
    """Keep Matplotlib's exact bins and patches, with raw membership counts."""
    from matplotlib.container import BarContainer

    heights, edges, artists = result
    containers = [artists] if isinstance(artists, BarContainer) else list(artists)
    if not all(isinstance(artist, BarContainer) for artist in containers):
        raise ValueError(f'layer {name!r}: interactive hist requires histtype: bar or barstacked')
    x = style['x']
    if len(containers) == 1:
        groups = [np.asarray(x).reshape(-1)]
    elif isinstance(x, np.ndarray) and x.ndim == 2:
        groups = list(x.T)
    else:
        groups = [np.asarray(values).reshape(-1) for values in x]
    native_heights = np.asarray(heights).reshape(len(containers), -1)
    keys = list(frame) if isinstance(frame, dict) else list(range(len(containers)))
    records = []
    for group, (values, container) in enumerate(zip(groups, containers)):
        convert = axes.convert_yunits if style.get('orientation') == 'horizontal' else axes.convert_xunits
        values = np.asarray(convert(values), dtype=float)
        series = f'{name}:{keys[group]}' if len(containers) > 1 or isinstance(frame, dict) else name
        counts, _ = np.histogram(values, bins=edges)
        finite = values[np.isfinite(values)]
        bins = []
        ids = []
        occurrences = {}
        for index, (left, right, count) in enumerate(zip(edges[:-1], edges[1:], counts)):
            row_id = f'bin:{float(left).hex()}:{float(right).hex()}'
            occurrence = occurrences.get(row_id, 0)
            occurrences[row_id] = occurrence + 1
            if occurrence:
                row_id += f':{occurrence}'
            digest = sha256(repr((series, axis_id, row_id)).encode('utf-8')).hexdigest()[:24]
            ids.append(row_id)
            bins.append({'id': f'jp-bin-{digest}', 'index': index, 'left': float(left), 'right': float(right),
                         'left_closed': True, 'right_closed': index == len(edges) - 2,
                         'count': int(count), 'height': float(native_heights[group, index])})
        channels = {'x': (edges[:-1] + edges[1:]) / 2, 'height': [p.get_height() for p in container.patches],
                    'bottom': [p.get_y() for p in container.patches],
                    'left': edges[:-1], 'right': edges[1:], 'count': counts}
        if style.get('orientation') == 'horizontal':
            channels.update(x=[p.get_width() for p in container.patches],
                            y=channels.pop('x'), bottom=[p.get_x() for p in container.patches])
            channels.pop('height')
        histogram = {'series': series, 'axes': axis_id, 'bins': bins,
                     'orientation': style.get('orientation', 'vertical'), 'sample_count': len(values),
                     'nonfinite_count': int(len(values) - len(finite)),
                     'underflow_count': int(np.sum(finite < edges[0])),
                     'overflow_count': int(np.sum(finite > edges[-1])),
                     'included_count': int(counts.sum())}
        records.append(MarkSeries(axes, axis_id, series, 'hist', ids, channels, container, options,
                                  histogram=histogram))
    return records


def _number(value):
    if isinstance(value, (np.number, int, float)):
        return float(value) if np.isfinite(value) else None
    return value if isinstance(value, str) else None


def _values(channels, index):
    values = {}
    for key, column in channels.items():
        value = column[0] if len(column) == 1 else column[index]
        output_key = {'height': 'y', 'c': 'z', 's': 'size'}.get(key, key)
        converted = _number(value)
        if converted is not None:
            values[output_key] = converted
    return values


def _rectangle(x0, y0, x1, y1):
    return ArtistPath.unit_rectangle().transformed(Affine2D().scale(x1 - x0, y1 - y0).translate(x0, y0))


def _plot_shapes(series):
    line = series.artist
    if line.get_markersize() <= 0:
        return
    marker = MarkerStyle(line.get_marker(), fillstyle=line.get_fillstyle())
    size = line.get_markersize() * line.figure.dpi / 72
    points = line.get_transform().transform(line.get_xydata())
    selected = np.arange(len(points))
    markevery = line.get_markevery()
    if markevery is not None:
        from matplotlib.lines import _mark_every_path

        # Use Matplotlib's selection for fractional spacing as well as index masks.
        indexed = ArtistPath(line.get_xydata())
        path = _mark_every_path(markevery, indexed, line.get_transform(), series.axes)
        selected_points = set(map(tuple, path.vertices))
        selected = (index for index, data in enumerate(indexed.vertices) if tuple(data) in selected_points)
    template = marker.get_path().transformed(marker.get_transform() + Affine2D().scale(size))
    face = marker.is_filled() and to_rgba(line.get_markerfacecolor())[-1] > 0
    stroke = (line.get_markeredgewidth() * line.figure.dpi / 72
              if to_rgba(line.get_markeredgecolor())[-1] > 0 else 0)
    if not face and not stroke:
        return
    for index in selected:
        point = points[index]
        if np.isfinite(point).all():
            path = template.transformed(Affine2D().translate(*point))
            yield index, _values(series.channels, index), path, point, face, stroke


def _scatter_shapes(series):
    artist = series.artist
    offsets = np.ma.asarray(artist.get_offsets(), dtype=float)
    points = artist.get_offset_transform().transform(offsets.filled(np.nan))
    paths = artist.get_paths()
    transforms = artist.get_transforms()
    faces, edges = artist.get_facecolors(), artist.get_edgecolors()
    widths = artist.get_linewidths()
    for index, (point, path, matrix) in enumerate(zip(points, cycle(paths), cycle(transforms))):
        face = bool(len(faces) and faces[index % len(faces), -1] > 0)
        stroke = (widths[index % len(widths)] * artist.figure.dpi / 72
                  if len(widths) and len(edges) and edges[index % len(edges), -1] > 0 else 0)
        if np.isfinite(point).all() and (face or stroke) and np.linalg.det(matrix[:2, :2]) != 0:
            transform = Affine2D(matrix.copy()) + artist.get_transform() + Affine2D().translate(*point)
            yield index, _values(series.channels, index), path.transformed(transform), point, face, stroke


def _bar_shapes(series):
    for index, patch in enumerate(series.artist.patches):
        if not patch.get_visible() or not patch.get_height() or not patch.get_width() or patch.get_alpha() == 0:
            continue
        path = patch.get_path().transformed(patch.get_transform())
        face = patch.get_fill() and patch.get_facecolor()[-1] > 0
        stroke = patch.get_linewidth() * patch.figure.dpi / 72 if patch.get_edgecolor()[-1] > 0 else 0
        if face or stroke:
            yield index, _values(series.channels, index), path, None, face, stroke


def _image_shapes(series):
    image = series.artist
    array = np.ma.masked_invalid(image.get_array())
    ny, nx = array.shape
    left, right, bottom, top = image.get_extent()
    if image.origin == 'upper':
        bottom, top = top, bottom
    xs, ys = np.linspace(left, right, nx + 1), np.linspace(bottom, top, ny + 1)
    index_by_cell = {tuple(cell): index for index, cell in enumerate(series.grid_indices or ())}
    visible = ~np.ma.getmaskarray(array)
    alpha = image.get_alpha()
    if alpha is not None:
        visible &= np.asarray(alpha) > 0
    for j, i in zip(*np.where(visible)):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
        values = {'x': (x0 + x1) / 2, 'y': (y0 + y1) / 2, 'z': float(array[j, i])}
        index = index_by_cell.get((j, i), j * nx + i)
        path = _rectangle(x0, y0, x1, y1).transformed(image.get_transform())
        yield index, values, path, None, True, 0


def _mesh_shapes(series):
    artist = series.artist
    array = np.ma.masked_invalid(artist.get_array())
    from matplotlib.collections import PolyQuadMesh

    edges = artist.get_coordinates()
    ny, nx = edges.shape[0] - 1, edges.shape[1] - 1
    array = array.reshape(ny, nx)
    cells = series.grid_indices
    if cells is None:
        x, y = (np.asarray(series.channels[key], dtype=float) for key in ('x', 'y'))
        ix = np.searchsorted(edges[0, :, 0], x, side='right') - 1
        iy = np.searchsorted(edges[:, 0, 1], y, side='right') - 1
        cells = zip(np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1))
    source_index = {}
    for index, (j, i) in enumerate(cells):
        if (0 <= j < ny and 0 <= i < nx and not np.ma.is_masked(array[j, i])
                and series.channels['z'][index] == array[j, i]):
            previous = source_index.setdefault((j, i), index)
            if series.id_values and series.id_values[index] < series.id_values[previous]:
                source_index[j, i] = index
    paths = iter(artist.get_paths())
    for j, i in np.ndindex(array.shape):
        if np.ma.is_masked(array[j, i]) and isinstance(artist, PolyQuadMesh):
            continue
        path = next(paths)
        index = source_index.get((j, i))
        if index is not None:
            yield index, _values(series.channels, index), path.transformed(artist.get_transform()), None, True, 0


def _visible_path(path, box, anchor, fill, stroke):
    bounds = path.get_extents().padded(stroke / 2)
    if not np.isfinite(bounds.extents).all() or bounds.width <= 0 or bounds.height <= 0:
        return None
    if not bounds.overlaps(box):
        return None
    if box.contains(*bounds.min) and box.contains(*bounds.max):
        center = anchor if anchor is not None else (bounds.min + bounds.max) / 2
        return path, center, False
    if not fill:
        if not path.intersects_bbox(box.padded(stroke / 2), filled=False):
            return None
        intersection = Bbox.intersection(bounds, box)
        return path, (intersection.min + intersection.max) / 2, True
    visible = path.clip_to_bbox(box.padded(stroke / 2))
    if not len(visible.vertices):
        return None
    clipped = visible.get_extents()
    if clipped.width <= 0 or clipped.height <= 0:
        return None
    if anchor is not None and box.contains(*anchor):
        center = anchor
    else:
        center = np.clip(np.mean(visible.vertices[:-1], axis=0), box.min, box.max)
    # Preserve the original Bezier corners. The companion clip is part of
    # the path's hit region and matches the SVG viewport exactly.
    return path, center, True


def _right_legend_rows(fig, renderer, to_svg, conversion):
    panel = fig._geometry.get('right_legend')
    legend = fig.ax.ax.get_legend()
    if not panel or legend is None or not getattr(legend, '_jarvis_bindings', None):
        return []

    # The right legend is always a single column. Assign the space between
    # entries at its midpoint so wrapped labels and swatches share one target.
    texts = [text.get_window_extent(renderer) for text in legend.get_texts()]
    box = legend.get_window_extent(renderer)
    edges = [box.ymax, *((a.ymin + b.ymax) / 2 for a, b in zip(texts, texts[1:])), box.ymin]
    left, right = [x * 72 / CSS_DPI for x in panel['legend_x_px']]
    series_by_artist = {id(mark.artist): mark.series for mark in fig._web_marks}
    rows = []
    for index, (key, label, artists) in enumerate(legend._jarvis_bindings):
        series = list(dict.fromkeys(series_by_artist[id(artist)] for artist in artists
                                    if id(artist) in series_by_artist))
        if not series:
            continue
        top, bottom = edges[index:index + 2]
        digest = sha256(repr((key, series)).encode('utf-8')).hexdigest()[:24]
        rows.append({'id': f'jp-legend-{digest}', 'label': label, 'series': series,
                     'bounds': [left, float(to_svg.transform((0, top))[1]), right - left,
                                (top - bottom) * conversion]})
    return rows


def rect_interaction(fig, renderer):
    figure = fig.fig
    svg_dpi = 96 if getattr(fig, '_web_preset', None) else 72
    width, height = figure.get_size_inches() * svg_dpi
    conversion = svg_dpi / figure.dpi
    to_svg = Affine2D().scale(conversion, -conversion).translate(0, height)
    axes, marks = {}, []
    for name, adapter in fig.axes.items():
        ax = getattr(adapter, 'ax', adapter)
        bounds = ax.get_window_extent()
        x, y = to_svg.transform((bounds.xmin, bounds.ymax))
        axes[name] = {'bounds': [x, y, bounds.width * conversion, bounds.height * conversion],
                      'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()),
                      'xscale': ax.get_xscale(), 'yscale': ax.get_yscale()}
        if ax.transData.is_affine:
            axes[name]['data_to_svg'] = (ax.transData + to_svg).get_matrix()[:2].tolist()
        if name == WEB_RIGHT_AXIS:
            axes[name]['shared_x'] = 'ax'
            axes[name]['bounds'] = axes['ax']['bounds']
            axes[name]['data_to_svg'][0] = axes['ax']['data_to_svg'][0]
    draw_shapes = {'plot': _plot_shapes, 'scatter': _scatter_shapes, 'imshow': _image_shapes,
                   'pcolor': _mesh_shapes, 'pcolormesh': _mesh_shapes}
    seen = {}
    for series in fig._web_marks:
        rectangular = series.kind in ('bar', 'hist')
        artist = series.artist.patches[0] if rectangular and series.artist.patches else series.artist
        if not rectangular:
            alpha = artist.get_alpha()
            if not artist.get_visible() or (alpha is not None and not np.any(np.asarray(alpha) > 0)):
                continue
        if rectangular and not series.artist.patches:
            continue
        if artist.get_clip_on():
            box = series.axes.get_window_extent()
            clip_bounds = axes[series.axis_id]['bounds']
        else:
            box = figure.bbox
            clip_bounds = [0, 0, width, height]
        shapes = _bar_shapes(series) if rectangular else draw_shapes[series.kind](series)
        for index, values, path, anchor, fill, stroke in shapes:
            visible = _visible_path(path, box, anchor, fill, stroke)
            if visible is None:
                continue
            path, center, clipped = visible
            row_id = series.id_values[index] if series.id_values is not None else f"{values.get('x')}:{values.get('y')}"
            address = (series.series, series.axis_id, row_id)
            duplicate = seen.get(address, 0)
            seen[address] = duplicate + 1
            digest = sha256(repr((*address, duplicate)).encode('utf-8')).hexdigest()[:24]
            mark_id = f'jp-mark-{digest}'
            hit = {'kind': 'svg_path', 'd': svg_path(path, to_svg), 'fill_rule': 'nonzero'}
            if not fill:
                hit['fill'] = False
            if stroke:
                hit['stroke_width'] = stroke * conversion
            if clipped:
                hit['clip_bounds'] = clip_bounds
            point = to_svg.transform(anchor if anchor is not None else center).tolist()
            marks.append({'kind': 'cell' if series.kind in ('imshow', 'pcolor', 'pcolormesh') else series.kind,
                          'id': mark_id, 'axes': series.axis_id, 'series': series.series, 'row_id': row_id,
                          'zorder': artist.get_zorder(),
                          'values': values, 'units': series.options.get('units', {}),
                          'svg_point': point, 'label_anchor': to_svg.transform(center).tolist(),
                          'hit_region': hit, 'accessible': series.options.get('accessible', False)})
            if series.histogram is not None:
                marks[-1]['bin'] = series.histogram['bins'][index]
    payload = {'schema_version': 1, 'figure': fig.name, 'view_box': svg_view_box(width, height),
               'axes': axes, 'marks': marks}
    if rows := _right_legend_rows(fig, renderer, to_svg, conversion):
        payload['legend'] = rows
    if histograms := [series.histogram for series in fig._web_marks if series.histogram is not None]:
        payload['histograms'] = histograms
    return payload


def add_svg_targets(path, payload):
    """Add stable SVG hit IDs to both vector marks and raster image cells."""
    group = ET.Element('g', {'id': 'jarvis-hit-regions', 'fill': 'transparent', 'stroke': 'none'})
    definitions = ET.SubElement(group, 'defs')
    clips = {}
    for mark in sorted(payload['marks'], key=lambda mark: mark['zorder']):
        hit = mark['hit_region']
        attrs = {'id': mark['id'], 'd': hit['d'], 'fill-rule': hit['fill_rule']}
        if not hit.get('fill', True):
            attrs['fill'] = 'none'
        if 'stroke_width' in hit:
            attrs.update(stroke='transparent', **{'stroke-width': str(hit['stroke_width'])})
        if 'clip_bounds' in hit:
            box = tuple(hit['clip_bounds'])
            if box not in clips:
                clips[box] = f'jp-hit-clip-{len(clips)}'
                clip = ET.SubElement(definitions, 'clipPath', {'id': clips[box]})
                ET.SubElement(clip, 'rect', dict(zip(('x', 'y', 'width', 'height'), map(str, box))))
            attrs['clip-path'] = f'url(#{clips[box]})'
        target = ET.SubElement(group, 'path', attrs)
        if mark['accessible']:
            target.set('tabindex', '0')
            target.set('role', 'img')
            values = ', '.join(f"{key} {value} {mark['units'].get(key, '')}".rstrip()
                               for key, value in mark['values'].items())
            if 'bin' in mark:
                bin_info = mark['bin']
                end = ']' if bin_info['right_closed'] else ')'
                values += f", bin [{bin_info['left']}, {bin_info['right']}{end}, count {bin_info['count']}"
            ET.SubElement(target, 'title').text = f"{mark['series']} · {mark['row_id']} · {values}"
    path = Path(path)
    xml = path.read_text(encoding='utf-8')
    path.write_text(xml.replace('</svg>', ET.tostring(group, encoding='unicode') + '\n</svg>', 1), encoding='utf-8')
