"""Opt-in report-card layout on the existing Web rectangular renderer."""
from math import ceil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..web_style import CSS_DPI, set_web_canvas_height


def fit_preset(fig):
    from .web_rect_runtime import _fit_category_labels, _place_header, _renderer

    geometry, figure, ax = fig._geometry, fig.fig, fig.ax.ax
    width, height = geometry['width_px'], geometry['height_px']
    if geometry['web_preset'] == 'hist_cover':
        # This is an embedding contract, not an automatic tight-bbox crop.
        left, bottom, right, top = geometry['preset_options']['axes_insets_px']
        ax.set_position([left / width, bottom / height, (width - left - right) / width,
                         (height - bottom - top) / height])
        set_web_canvas_height(figure, height)
        if fig._layout_title is not None:
            fig._layout_title.set(transform=figure.transFigure, x=left / width, y=1 - 8 / height,
                               ha='left', va='top')
        return

    renderer = _fit_category_labels(fig, _renderer(figure))
    scale = CSS_DPI / figure.dpi
    left, bottom, right, _ = geometry['resolved_insets_px']
    current_left = ax.bbox.xmin * scale
    ybox = ax.yaxis.get_tightbbox(renderer)
    if ybox is not None:
        left = max(left, current_left - ybox.xmin * scale + 8)
    xbox = ax.xaxis.get_tightbbox(renderer)
    if xbox is not None:
        bottom = max(bottom, (ax.bbox.ymin - xbox.ymin) * scale + 8)
    left, bottom = ceil(left), 8 * ceil(bottom / 8)
    if width - left - right < 32:
        raise ValueError(f'figure {fig.name!r}: diagnostic Y labels leave no room for the plot')
    top = 8 * ceil(max(16, _place_header(fig, renderer, width, height, width - right)) / 8)
    minimum = geometry['preset_options']['minimum_plot_height_px']
    settings = fig.frame['ax'].get('ticks', {}).get('y', {})
    if settings.get('labels', settings.get('labs')) is not None:
        from matplotlib.ticker import NullLocator

        ax.yaxis.set_minor_locator(NullLocator())
        labels = [label for label in ax.get_yticklabels() if label.get_visible() and label.get_text()]
        text_height = max((label.get_window_extent(renderer).height * scale for label in labels), default=0)
        # Authored animal IDs are rows: preserve every row, including inverted axes.
        minimum = max(minimum, len(labels) * (text_height + geometry['preset_options']['label_gap_px']))
    height = 8 * ceil(max(height, top + bottom + minimum) / 8)
    set_web_canvas_height(figure, height)
    ax.set_position([left / width, bottom / height, (width - left - right) / width,
                     (height - top - bottom) / height])
    _place_header(fig, renderer, width, height, width - right)


def css_svg_canvas(path, figure):
    """Express only the new cards in CSS-pixel SVG space, including native clips."""
    namespace = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', namespace)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    root = ET.parse(path).getroot()
    width, height = np.round(figure.get_size_inches() * CSS_DPI, 8)
    root.set('width', f'{width:g}px')
    root.set('height', f'{height:g}px')
    root.set('viewBox', f'0 0 {width:g} {height:g}')
    root.set('role', 'img')
    title = root.find(f'{{{namespace}}}title')
    if title is not None:
        title.set('id', 'jp-accessible-title')
        root.set('aria-labelledby', 'jp-accessible-title')
    group = ET.Element(f'{{{namespace}}}g', {'transform': f'scale({CSS_DPI / 72:.15g})'})
    for child in list(root):
        if child.tag.rsplit('}', 1)[-1] not in ('title', 'desc', 'metadata'):
            root.remove(child)
            group.append(child)
    root.append(group)
    Path(path).write_text(ET.tostring(root, encoding='unicode'), encoding='utf-8')
