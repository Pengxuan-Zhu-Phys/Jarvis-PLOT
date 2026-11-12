"""Size the dashboard style in CSS pixels before handing it to Matplotlib."""

from math import floor


CSS_DPI = 96
WEB_VARIANTS = ('1x1', '2x1', '3x1', '4x1', '6x1')
WEB_FAMILIES = tuple(f'web{size}' for size in WEB_VARIANTS)
WEB_PIE_CARDS = ('pie', 'half_pie')


def size_web_card(card):
    geometry = card['Geometry']
    columns = geometry['columns']
    height = geometry['height_px']
    page_width = geometry['page_width_px']
    inset = geometry['page_inset_px']
    gap = geometry['column_gap_px']
    track_width = (page_width - 2 * inset - 11 * gap) / 12
    css_width = columns * track_width + (columns - 1) * gap
    width = floor(css_width + 0.5)
    geometry.update(css_width_px=css_width, width_px=width)

    # Backend lengths use inches/points. The card and the browser use pixels.
    frame = card['Frame']
    frame['figure'].update(figsize=[width / CSS_DPI, height / CSS_DPI], dpi=CSS_DPI)
    if 'axes_insets_px' in geometry:
        left, bottom, right, top = geometry['axes_insets_px']
        frame['axes']['ax']['rect'] = [left / width, bottom / height,
                                      1 - (left + right) / width, 1 - (bottom + top) / height]
    return card


def apply_web_fonts(frame, families):
    from matplotlib.font_manager import fontManager

    installed = {face.name.casefold() for face in fontManager.ttflist}
    available = [family for family in families if family.casefold() in installed]
    axis = frame['ax']
    axis['title_params']['fontfamily'] = available
    if 'ticks' in axis:
        axis['ticks']['both']['labelfontfamily'] = available
    for label in axis.get('labels', {}).values():
        label['fontfamily'] = available
    axis['legend']['prop']['family'] = available
