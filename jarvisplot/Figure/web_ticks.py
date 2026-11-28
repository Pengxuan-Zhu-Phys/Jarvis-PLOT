"""Measured ticks for the BeefCOT Web grids; no paper-axis defaults live here."""
from copy import copy
from math import ceil, floor, log10
import re

import numpy as np
from matplotlib.category import UnitData
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, NullLocator

from ..web_style import CSS_DPI, WEB_RIGHT_AXIS
from .layout_runtime import apply_tick_label_props

LABEL_GAP_PX = 6
MINOR_PITCH_PX = 4


def record_histogram(fig, ax, layer, style, result):
    """Keep only final native edges and axis semantics, never the input table."""
    direction = 'y' if style.get('orientation') == 'horizontal' else 'x'
    convert = ax.ax.convert_yunits if direction == 'y' else ax.ax.convert_xunits
    fig._web_histograms.append({
        'axes': layer['layer_spec']['axes'], 'direction': direction,
        'edges': np.asarray(convert(result[1]), dtype=float),
        'count': not style.get('density', False) and style.get('weights') is None,
    })


def prepare_axis(fig, name, direction):
    ax = fig.axes[name]
    axis = ax.xaxis if direction == 'x' else ax.yaxis
    settings = fig.frame.get(name, {}).get('ticks', {}).get(direction, {})
    positions = settings.get('positions', settings.get('pos'))
    labels = settings.get('labels', settings.get('labs'))
    if isinstance(axis.get_units(), UnitData) and positions is None:
        native = axis.get_converter().axisinfo(axis.get_units(), axis)
        axis.set_major_locator(native.majloc)
        axis.set_major_formatter(native.majfmt)
    if positions is not None:
        fig._apply_manual_ticks(ax, direction, settings)
    elif labels is not None:
        positions = axis.get_majorticklocs()
        if len(positions) != len(labels):
            raise ValueError('Web tick labels without positions must match the native tick count; specify positions')
        axis.set_major_locator(FixedLocator(positions))
        axis.set_major_formatter(FixedFormatter(labels))
    if 'format' in settings and labels is None:
        fmt = settings['format']
        axis.set_major_formatter(FuncFormatter(lambda value, _: fmt.format(x=value)))
    apply_tick_label_props(fig, ax, direction, settings)


def _histograms(fig, name):
    return [hist for hist in fig._web_histograms if hist['axes'] == name]


def _count_axis(fig, name, direction):
    semantic = fig.frame.get(name, {}).get('ticks', {}).get(direction, {}).get('semantic', 'auto')
    if semantic != 'auto':
        return semantic == 'count'
    histograms = [h for h in _histograms(fig, name) if h['direction'] != direction]
    if histograms:
        return all(h['count'] for h in histograms)
    label = fig.frame.get(name, {}).get('labels', {}).get(direction, '')
    return str(label).strip().lower() == 'n' or bool(re.search(r'\b(animals?|carcases?|carcasses?|pieces?|counts?|quantit(?:y|ies)|heads?)\b|动物数|件数|头数|数量', str(label), re.I))


def _nice_steps(span):
    exponent = floor(log10(span))
    return sorted({m * 10. ** e for e in range(exponent - 3, exponent + 2)
                   for m in (1, 2, 2.5, 5, 10)})


def _formatters(values, step, custom):
    if custom is not None:
        return [custom.format(x=value) for value in values]
    exponent = floor(log10(step)) if step > 0 else 0
    fraction = step / 10. ** exponent
    decimals = max(0, -exponent + (not np.isclose(fraction, round(fraction))))
    scientific = (decimals > 6 or max(np.abs(values), default=0) >= 1e6
                  or any(0 < abs(value) < 1e-5 for value in values))
    for precision in range(int(decimals), 17):
        def number(value):
            value = 0. if abs(value) < step * 1e-10 else value
            if value == 0:
                return '0'
            if scientific:
                text = f'{value:.{max(0, precision + exponent)}e}'
                mantissa, power = text.split('e')
                text = mantissa.rstrip('0').rstrip('.') + 'e' + power if '.' in mantissa else text
                text = re.sub(r'e\+?(-?)0*(\d+)', r'e\1\2', text)
            else:
                text = f'{value:.{precision}f}'
                if '.' in text:
                    text = text.rstrip('0').rstrip('.')
            return text.replace('-', '\N{MINUS SIGN}')
        labels = [number(value) for value in values]
        if len(set(labels)) == len(labels):
            return labels
    return [str(value) for value in values]


def _boxes(ax, direction, positions, labels, renderer):
    axis = ax.xaxis if direction == 'x' else ax.yaxis
    tick = axis.get_major_ticks(1)[0]
    prototype = tick.label1 if tick.label1.get_visible() else tick.label2
    boxes = []
    for value, text in zip(positions, labels):
        label = copy(prototype)
        label.set_text(text)
        label.set_visible(True)
        point = list(label.get_position())
        point[0 if direction == 'x' else 1] = value
        label.set_position(point)
        boxes.append(label.get_window_extent(renderer))
    return boxes


def _fits(ax, direction, positions, labels, renderer):
    if len(set(labels)) != len(labels):
        return False
    index = 0 if direction == 'x' else 1
    boxes = sorted(_boxes(ax, direction, positions, labels, renderer), key=lambda b: b.min[index])
    gap = LABEL_GAP_PX * ax.figure.dpi / CSS_DPI
    return all(b.min[index] - a.max[index] >= gap for a, b in zip(boxes, boxes[1:]))


def _thin_minor(ax, direction, positions, major):
    transform = ax.get_xaxis_transform() if direction == 'x' else ax.get_yaxis_transform()
    index = 0 if direction == 'x' else 1
    def pixels(values):
        points = np.zeros((len(values), 2))
        points[:, index] = values
        return transform.transform(points)[:, index] * CSS_DPI / ax.figure.dpi
    major_pixels = pixels(major)
    kept, previous = [], -np.inf
    order = np.argsort(pixels(positions))
    for i in order:
        value = positions[i]
        pixel = pixels([value])[0]
        if pixel - previous < MINOR_PITCH_PX or np.any(abs(major_pixels - pixel) < MINOR_PITCH_PX):
            continue
        kept.append(value)
        previous = pixel
    return sorted(kept)


def _select(ax, direction, low, high, edges, integer, custom, renderer, endpoints=False):
    span = high - low
    length = (ax.bbox.width if direction == 'x' else ax.bbox.height) * CSS_DPI / ax.figure.dpi
    maximum = max(2, int(length / 40) + 1)
    visible = edges[(edges >= low) & (edges <= high)] if edges is not None else None
    if visible is not None and not len(visible):
        return np.array([]), []
    def labels(values):
        differences = np.diff(values)
        step = min(differences) if len(differences) else span
        return _formatters(values, step, custom)
    if visible is not None and len(visible):
        text = labels(visible)
        if _fits(ax, direction, visible, text, renderer):
            return visible, text
    for step in _nice_steps(span):
        if integer and (step < 1 or not np.isclose(step, round(step))):
            continue
        count = (high - low) / step
        if count > 200 or (visible is None and count > maximum):
            continue
        if visible is not None:
            on_grid = np.isclose(visible / step, np.round(visible / step), atol=1e-8, rtol=0)
            values = np.unique([visible[0], *visible[on_grid], visible[-1]])
        else:
            start = ceil(low / step - 1e-10)
            end = floor(high / step + 1e-10)
            values = np.arange(start, end + 1, dtype=float) * step
        if not len(values):
            continue
        text = labels(values)
        if _fits(ax, direction, values, text, renderer):
            if visible is None and endpoints:
                anchors = [value for value in (low, high) if not integer or float(value).is_integer()]
                if low <= 0 <= high:
                    anchors.append(0)
                kept = np.unique(anchors)
                if not _fits(ax, direction, kept, labels(kept), renderer):
                    continue
                for value in values:
                    trial = np.unique([*kept, value])
                    if _fits(ax, direction, trial, labels(trial), renderer):
                        kept = trial
                values, text = kept, labels(kept)
            return values, text
    # Very narrow axes may not fit both ends. Prefer zero, then the ends.
    candidates = visible if visible is not None and len(visible) else np.array([low, high])
    if visible is None and low <= 0 <= high:
        candidates = np.unique([*candidates, 0])
    if integer:
        candidates = candidates[np.array([float(value).is_integer() for value in candidates])]
    if not len(candidates):
        return np.array([]), []
    priority = list(dict.fromkeys([*candidates[candidates == 0], candidates[0], candidates[-1]]))
    kept = np.array([], dtype=float)
    for value in priority:
        trial = np.unique([*kept, value])
        if _fits(ax, direction, trial, labels(trial), renderer):
            kept = trial
    return kept, labels(kept)


def fit_ticks(fig, renderer):
    """Select positions and labels on the current, already laid-out plot box."""
    for name in ('ax', WEB_RIGHT_AXIS):
        if name not in fig.axes:
            continue
        ax = fig.axes[name]
        for direction in ('x', 'y') if name == 'ax' else ('y',):
            settings = fig.frame.get(name, {}).get('ticks', {}).get(direction, {})
            axis = ax.xaxis if direction == 'x' else ax.yaxis
            if ({'positions', 'pos', 'labels', 'labs'} & settings.keys()
                    or isinstance(axis.get_units(), UnitData)
                    or (ax.get_xscale() if direction == 'x' else ax.get_yscale()) != 'linear'):
                continue
            for tick in axis.get_major_ticks():
                for label in (tick.label1, tick.label2):
                    if direction == 'x' and 'labelha' not in settings:
                        label.set_ha('center')
                    if direction == 'y' and 'labelva' not in settings:
                        label.set_va('center')
            limits = ax.get_xlim() if direction == 'x' else ax.get_ylim()
            explicit_count = settings.get('semantic') == 'count'
            if explicit_count and fig.frame.get(name, {}).get(f'{direction}lim') is None:
                # Native empty hist autoscaling is slightly negative around zero.
                # Count semantics supplies the useful empty domain without touching
                # authored limits or the histogram itself.
                limits = (0, max(1, limits[1]))
                (ax.set_xlim if direction == 'x' else ax.set_ylim)(limits)
            low, high = sorted(limits)
            if explicit_count:
                low = max(0, low)
                if high <= low:
                    values = [0] if high == 0 else []
                    axis.set_major_locator(FixedLocator(values))
                    axis.set_major_formatter(FixedFormatter(_formatters(values, 1, settings.get('format'))))
                    axis.set_minor_locator(NullLocator())
                    continue
            histograms = [h for h in _histograms(fig, name) if h['direction'] == direction]
            edges = np.unique(np.concatenate([h['edges'] for h in histograms])) if histograms else None
            values, labels = _select(ax, direction, low, high, None if explicit_count else edges, _count_axis(fig, name, direction),
                                     settings.get('format'), renderer,
                                     endpoints=fig.frame.get(name, {}).get(f'{direction}lim') is not None)
            anchors = [value for value in getattr(fig, '_web_tick_anchors', {}).get((name, direction), [])
                       if low <= value <= high and (not explicit_count or float(value).is_integer())]
            if anchors:
                kept = np.unique(anchors)
                def text(points):
                    return _formatters(points, min(np.diff(points)) if len(points) > 1 else high - low,
                                       settings.get('format'))
                if _fits(ax, direction, kept, text(kept), renderer):
                    priority = [values[0], values[-1], *values[values == 0], *values] if len(values) else []
                    for value in dict.fromkeys(priority):
                        trial = np.unique([*kept, value])
                        if _fits(ax, direction, trial, text(trial), renderer):
                            kept = trial
                    values, labels = kept, text(kept)
            axis.set_major_locator(FixedLocator(values))
            axis.set_major_formatter(FixedFormatter(labels))
            minor = _thin_minor(ax, direction, edges[(edges >= low) & (edges <= high)], values) if edges is not None else []
            axis.set_minor_locator(FixedLocator(minor) if len(minor) else NullLocator())
            axis.set_minor_formatter(FixedFormatter([''] * len(minor)))
            apply_tick_label_props(fig, ax, direction, settings)
            # Locator changes must not autoscale the data or the bin geometry.
            assert tuple(ax.get_xlim() if direction == 'x' else ax.get_ylim()) == tuple(limits)


def reserve_x_margins(fig, renderer):
    """Leave room around centered edge labels; keep full-width grid columns fixed."""
    if fig._geometry['columns'] == 12:
        return False
    ax = fig.ax.ax
    width = fig.fig.get_figwidth() * CSS_DPI
    scale = CSS_DPI / fig.fig.dpi
    low, high = sorted(ax.get_xlim())
    boxes = [label.get_window_extent(renderer) for label in ax.get_xticklabels()
             if label.get_visible() and label.get_text() and low <= label.get_position()[0] <= high]
    left = max((4 - box.xmin * scale for box in boxes), default=0)
    right = max((box.xmax * scale - width + 4 for box in boxes), default=0)
    left, right = max(0, left), max(0, right)
    if max(left, right) < .25:
        return False
    x, y, w, h = ax.get_position(original=True).bounds
    if w * width - left - right <= 16:
        return False
    ax.set_position([x + left / width, y, w - (left + right) / width, h])
    return True
