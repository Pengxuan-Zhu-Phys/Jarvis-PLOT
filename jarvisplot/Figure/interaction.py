"""Export stable mark geometry in the SVG viewBox coordinate system."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.path import Path as ArtistPath
from matplotlib.transforms import Affine2D


_COMMANDS = {
    ArtistPath.MOVETO: 'M',
    ArtistPath.LINETO: 'L',
    ArtistPath.CURVE3: 'Q',
    ArtistPath.CURVE4: 'C',
    ArtistPath.CLOSEPOLY: 'Z',
}


def svg_path(path, transform):
    commands = []
    for coordinates, code in path.iter_segments(transform=transform, simplify=False):
        command = _COMMANDS[code]
        if command != 'Z':
            command += ' ' + ' '.join(f'{value:.9f}'.rstrip('0').rstrip('.') for value in coordinates)
        commands.append(command)
    return ' '.join(commands)


def svg_view_box(width, height):
    # Match the SVG backend's six-decimal dimensions for consumers comparing viewBoxes.
    return [0, 0, round(float(width), 6), round(float(height), 6)]


def pie_interaction(name, figure, ax, series, slices, patches, anchors):
    ax.apply_aspect()
    points_per_pixel = 72 / figure.dpi
    width, height = (float(length) * 72 for length in figure.get_size_inches())
    to_svg = Affine2D().scale(points_per_pixel, -points_per_pixel).translate(0, height)
    bounds = ax.get_window_extent()
    x, y = to_svg.transform((bounds.xmin, bounds.ymax))
    marks = []
    for item, patch, anchor in zip(slices, patches, anchors):
        if patch.theta1 == patch.theta2:
            continue
        marks.append({
            'kind': 'sector', 'axes': 'ax', 'series': series, 'row_id': item.row_id,
            'hit_region': {'kind': 'svg_path', 'd': svg_path(patch.get_path(), patch.get_transform() + to_svg),
                           'fill_rule': 'nonzero'},
            'label_anchor': (ax.transData + to_svg).transform(anchor).tolist(),
        })
    return {
        'schema_version': 1,
        'figure': name,
        'view_box': svg_view_box(width, height),
        'axes': {'ax': {'bounds': [float(x), float(y), bounds.width * points_per_pixel,
                                  bounds.height * points_per_pixel]}},
        'marks': marks,
    }


def write_interaction(path, payload):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write('\n')
        os.replace(temporary, path)
