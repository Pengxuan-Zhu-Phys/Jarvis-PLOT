"""Web forest row geometry and export from the existing native forest canvas."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .web_style import CSS_DPI


def web_row_settings(info):
    settings = info['web_rows']
    defaults = {'width_px': 560, 'row_height_px': 32}
    if not isinstance(settings, dict) or set(settings) - defaults.keys():
        raise ValueError('web_rows accepts width_px and row_height_px')
    result = {**defaults, **settings}
    for key, minimum in (('width_px', 64), ('row_height_px', 16)):
        value = result[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f'web_rows.{key} must be an integer of at least {minimum} CSS pixels')
    return result


def web_forest_info(info):
    """Keep original coordinates and classes while the HTML table owns row text."""
    info = deepcopy(info)
    info['web_rows'] = web_row_settings(info)
    info.setdefault('x', {}).setdefault('reference', 0)
    info['columns'] = []
    for key in ('title', 'header_note', 'description', 'meta'):
        info.pop(key, None)
    info['frame'] = {'ax': {'legend': False}}
    forest = info.setdefault('forest', {})
    forest.setdefault('box', {}).pop('annotation', None)
    forest.setdefault('overlays', {}).pop('annotation', None)
    forest.setdefault('grid', {})['show'] = False
    forest.setdefault('rows', {}).update(fills=['none'], separators=False, legend_heading='')
    return info


def size_web_forest(info, geometry, typography):
    settings = web_row_settings(info)
    mm = 25.4 / CSS_DPI
    height = settings['row_height_px'] * mm
    geometry.update(width_mm=settings['width_px'] * mm, row_pitch_mm=height, row_band_mm=height,
                    plot_y_mm=height / 2, point_band_mm=height - 8 * mm, cell_y_mm=2 * mm,
                    header_mm=48 * mm, top_axis_y_mm=40 * mm, top_tick_y_mm=29 * mm,
                    x_label_y_mm=12 * mm, column_header_y_mm=24 * mm,
                    margin_left_mm=12 * mm, margin_right_mm=12 * mm, value_column_mm=0)
    explicit = info.get('forest', {}).get('typography', {})
    for key, size in (('tick_pt', 8.25), ('header_pt', 9)):
        if key not in explicit:
            typography[key] = size


def export_web_rows(figure):
    """Crop native artists with one global x transform, hiding other rows."""
    import matplotlib as mpl
    from matplotlib.transforms import Bbox

    layout = figure.forest_layout
    settings = web_row_settings(figure.info)
    geometry = layout['geometry']
    width = settings['width_px']
    row_height = settings['row_height_px']
    output = Path(figure.dir)
    asset_dir = output / f'{figure.name}.web'
    row_files = {row['row']: f'row-{sha256(row["row"].encode("utf-8")).hexdigest()}.svg'
                 for row in layout['rows']}
    states = [(artist, artist.get_visible()) for artist in figure.axes['ax'].get_children()]
    other_axes = [(ax, ax.get_visible()) for ax in figure.fig.axes if ax is not figure.axes['ax']]
    reference = figure._forest_reference
    row_artists = figure._forest_row_artists

    def save(path, top_mm, height_mm):
        crop = Bbox.from_bounds(0, (layout['height_mm'] - top_mm - height_mm) / 25.4,
                               layout['width_mm'] / 25.4, height_mm / 25.4)
        figure.fig.savefig(path, format='svg', bbox_inches=crop, pad_inches=0, transparent=True,
                           metadata={'Title': figure.name, 'Creator': 'JarvisPLOT'})
        xml = path.read_text(encoding='utf-8')
        # A browser need not have Matplotlib's bundled fonts installed. Keep
        # textual header ticks readable with a sans-serif system fallback.
        xml = re.sub(r"font-family: ([^;\"]+)", r"font-family: \1, sans-serif", xml)
        path.write_text(xml.replace('<svg ', '<svg overflow="hidden" ', 1), encoding='utf-8')

    try:
        with TemporaryDirectory(dir=output) as temporary, mpl.rc_context(
            {'svg.fonttype': 'none', 'text.hinting': 'none', 'text.usetex': False}
        ):
            stage = Path(temporary)
            for ax, _ in other_axes:
                ax.set_visible(False)
            for artist, visible in states:
                artist.set_visible(visible and artist in figure._forest_header_artists)
            save(stage / 'header.svg', 0, geometry['header_mm'])
            for row in layout['rows']:
                selected = set(row_artists[row['row']])
                for artist, visible in states:
                    artist.set_visible(visible and (artist in selected or artist is reference))
                save(stage / row_files[row['row']], row['top_mm'], row_height * 25.4 / CSS_DPI)
            asset_dir.mkdir(exist_ok=True)
            for path in stage.iterdir():
                os.replace(path, asset_dir / path.name)
    finally:
        for artist, visible in states:
            artist.set_visible(visible)
        for ax, visible in other_axes:
            ax.set_visible(visible)

    left = geometry['plot_left_mm'] * CSS_DPI / 25.4
    right = geometry['plot_right_mm'] * CSS_DPI / 25.4
    low, high = layout['shared_domain']
    scale = (right - left) / (high - low)
    return {**settings, 'header_height_px': 48, 'header': f'{asset_dir.name}/header.svg',
            'rows': {key: f'{asset_dir.name}/{filename}' for key, filename in row_files.items()},
            'plot_x_px': [left, right], 'x_to_css': [scale, left - low * scale],
            'x_label': figure.info.get('x', {}).get('label', ''),
            'view_box': [0, 0, width * 72 / CSS_DPI, row_height * 72 / CSS_DPI]}
