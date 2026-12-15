"""Pink physical design guides on top of the finished Swiss-column pie."""

from matplotlib.patches import Arc

from ..web_style import CSS_DPI


def draw_pie_reference(fig, cfg):
    canvas = fig.fig
    tag = 'pie-design-reference'
    if not cfg['show'] or any(ax.get_label() == tag for ax in canvas.axes):
        return

    chart = fig.ax.ax
    geometry = fig._geometry
    spec = fig._pie_input
    web = 'width_px' in geometry
    units_per_inch, unit = (CSS_DPI, 'px') if web else (25.4, 'mm')
    width, height = (size * units_per_inch for size in canvas.get_size_inches())
    bounds = chart.get_position()
    left, right = bounds.x0 * width, bounds.x1 * width
    bottom, top = bounds.y0 * height, bounds.y1 * height
    x_min, x_max = chart.get_xlim()
    y_min, y_max = chart.get_ylim()
    radius = (right - left) / (x_max - x_min)
    center_x = left - x_min * radius
    center_y = bottom - y_min * (top - bottom) / (y_max - y_min)
    inner = radius * spec.inner_radius
    spacing = geometry['pie'] if web else geometry
    margin = spacing['inset_px' if web else 'margin_mm']
    columns = geometry['columns' if web else 'grid_columns']
    mm = units_per_inch / 25.4

    overlay = canvas.add_axes([0, 0, 1, 1], label=tag, zorder=10000)
    overlay.set(xlim=(0, width), ylim=(0, height))
    overlay.set_axis_off()
    overlay.patch.set_alpha(0)
    grid_style = cfg['grid']['plot']
    line_style = cfg['measure']['plot']
    text_style = cfg['labels']['text']

    border, = overlay.plot([0, width, width, 0, 0], [0, 0, height, height, 0], **grid_style)
    border.set_gid('pie-canvas-border')
    if web:
        css_width = geometry['css_width_px']
        gap = geometry['column_gap_px'] * width / css_width
        column_width = (width - (columns - 1) * gap) / columns
        starts = [index * (column_width + gap) for index in range(columns)]
        edges = [edge for start in starts for edge in (start, start + column_width)]
    else:
        column_width = (width - 2 * margin) / columns
        edges = [margin + index * column_width for index in range(columns + 1)]
        starts = edges[:-1]
    if not getattr(fig, 'design', False):
        for index, x in enumerate(edges):
            line, = overlay.plot([x, x], [0, height], **grid_style)
            line.set_gid(f'pie-grid-{index:02d}')
    for index, x in enumerate(starts, 1):
        label_y = height - (5.5 if web else 0.95 * mm)
        overlay.text(x + column_width / 2, label_y, f'{index:02d}',
                     **{'ha': 'center', 'va': 'center', **text_style})

    def diameter(y, r, name):
        x0, x1 = center_x - r, center_x + r
        line, = overlay.plot([x0, x1], [y, y], **line_style)
        line.set_gid(f'pie-{name.lower()}-diameter')
        for x in (x0, x1):
            overlay.plot([x, x], [y - 0.4 * mm, y + 0.4 * mm], **line_style)
        if not web or name == 'Inner':
            overlay.text(center_x, y + 0.55 * mm, f'{name} Ø {2 * r:.2f} {unit}',
                         **{'ha': 'center', 'va': 'bottom', **text_style})

    def outline(r):
        overlay.add_patch(Arc((center_x, center_y), 2 * r, 2 * r, theta1=spec.start_angle - spec.sweep,
                              theta2=spec.start_angle, **cfg['edge']['Circle']))

    outline(radius)
    outer_y = bottom - margin / 2
    if 0 <= center_x - radius and center_x + radius <= width:
        for x in (center_x - radius, center_x + radius):
            overlay.plot([x, x], [outer_y, center_y], **grid_style)
        diameter(outer_y, radius, 'Outer')
    if inner > 0:
        outline(inner)
        if bottom - mm <= center_y <= top + mm and 0 <= center_x - inner and center_x + inner <= width:
            diameter(center_y, inner, 'Inner')

    sizes = [f'Canvas {width:.2f} × {height:.2f} {unit}', f'Side inset {margin:.2f} {unit}']
    if web or spec.sweep < 360:
        sizes.append(f'Outer Ø {2 * radius:.2f} {unit}')
        if inner > 0:
            sizes.append(f'Inner Ø {2 * inner:.2f} {unit}')
    title = next((text for text in chart.texts if text.get_transform() == canvas.transFigure), None)
    legend = chart.get_legend()
    if web:
        from matplotlib.backends.backend_agg import RendererAgg

        renderer = RendererAgg(int(canvas.bbox.width), int(canvas.bbox.height), canvas.dpi)
        units_per_pixel = units_per_inch / canvas.dpi
        if title is not None:
            sizes.append(f'Title gap {title.get_window_extent(renderer).ymin * units_per_pixel - top:.2f} {unit}')
        if legend is not None:
            sizes.append(f'Legend gap {bottom - legend.get_window_extent(renderer).ymax * units_per_pixel:.2f} {unit}')
    else:
        if title is not None:
            sizes.append(f"Title gap {spacing['title_gap_mm']:.2f} {unit}")
        if legend is not None:
            sizes.append(f"Legend gap {spacing['legend_gap_mm']:.2f} {unit}")
    overlay.text(width - margin, top - margin, '\n'.join(sizes),
                 **{'ha': 'right', 'va': 'top', **text_style})
