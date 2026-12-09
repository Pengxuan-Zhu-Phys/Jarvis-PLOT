"""Single-source CSV input and shares for the native pie layer."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import fsum, isfinite
from pathlib import Path

from .Figure.style_runtime import normalize_style_tokens, resolve_style_bundle_payload
from .web_style import WEB_FAMILIES, WEB_PIE_CARDS

SWISS_PIE_STYLE = ('pie', 'swiss_column')


def is_pie_layer(layer):
    return isinstance(layer, dict) and layer.get('method') == 'pie'


def has_pie_layer(figure):
    layers = figure.get('layers') if isinstance(figure, dict) else None
    return isinstance(layers, list) and any(is_pie_layer(layer) for layer in layers)


def pie_style_tokens(figure):
    style = normalize_style_tokens(figure.get('style', SWISS_PIE_STYLE))
    if isinstance(style, list) and len(style) == 1 and style[0] in WEB_FAMILIES:
        return [style[0], 'pie']
    return style


def is_pie_style(style):
    return (style in (['pie'], list(SWISS_PIE_STYLE))
            or (isinstance(style, list) and len(style) == 2
                and style[0] in WEB_FAMILIES and style[1] in WEB_PIE_CARDS))


@dataclass(frozen=True)
class PieInput:
    context: str
    dataset: dict
    label: str
    value: str
    inner_radius: float
    start_angle: float
    sweep: float
    labels: str
    label_box: bool
    label_overflow: str
    row_id: str | None
    color: str | None
    series: str
    interaction: bool


@dataclass(frozen=True)
class PieSlice:
    row: int
    label: str
    fraction: float
    row_id: str | None
    color: str | None

    @property
    def percent(self):
        return '<0.1%' if self.fraction < 0.001 else f'{self.fraction:.1%}'

    @property
    def legend_label(self):
        return f'{self.label} ({self.percent})'


def pie_input(figure, config, *, styles=None):
    layers = figure.get('layers') or []
    layer = next(layer for layer in layers if is_pie_layer(layer))
    context = f"figure {figure.get('name')!r}, pie layer {layer.get('name') or 'pie'!r}"
    if len(layers) != 1 or layer.get('axes') != 'ax' or figure.get('type'):
        raise ValueError(f'{context}: pie requires a standalone figure with one layer on ax')
    style = pie_style_tokens(figure)
    if not is_pie_style(style):
        raise ValueError(f'{context}: use a pie card such as [pie, swiss_column], [web2x1, pie] or [web2x1, half_pie]')
    frame = figure.get('frame') or {}
    if not isinstance(frame, dict) or set(frame) - {'ax'} or not isinstance(frame.get('ax', {}), dict):
        raise ValueError(f'{context}: the pie style owns the figure frame; configure title and legend under frame.ax')
    if set(frame.get('ax', {})) - {'title', 'title_params', 'subtitle', 'subtitle_params', 'legend'}:
        raise ValueError(f'{context}: frame.ax accepts title, subtitle, their text parameters and legend for pie')
    legend = frame.get('ax', {}).get('legend', True)
    if not isinstance(legend, bool) and (
        not isinstance(legend, dict) or set(legend) - {'enabled', 'fontsize', 'prop'}
    ):
        raise ValueError(f'{context}: pie legend accepts enabled, fontsize and prop')
    if {'legend', 'colorbar', 'share_data'} & layer.keys() or layer.get('combine', 'concat') != 'concat':
        raise ValueError(f'{context}: pie owns its legend and requires one uncombined CSV source')

    blocks = layer.get('data')
    if (not isinstance(blocks, list) or len(blocks) != 1 or not isinstance(blocks[0], dict)
            or set(blocks[0]) != {'source'} or not isinstance(blocks[0]['source'], str)):
        raise ValueError(f'{context}: data must contain exactly one named CSV source without transforms')
    source = blocks[0]['source']
    context += f', dataset {source!r}'
    dataset = next((entry for entry in config.get('DataSet') or ()
                    if isinstance(entry, dict) and entry.get('name') == source), None)
    if (dataset is None or dataset.get('type') != 'csv' or not isinstance(dataset.get('path'), str)
            or dataset.get('transform')):
        raise ValueError(f'{context}: declare a single CSV path without dataset transforms')

    coordinates = layer.get('coordinates')
    required = {'label', 'value'}
    if (not isinstance(coordinates, dict) or not required <= coordinates.keys()
            or set(coordinates) - (required | {'id', 'color'})
            or not all(isinstance(name, str) and name.strip() for name in coordinates.values())):
        raise ValueError(f'{context}: coordinates require literal label and value columns, with optional id and color')
    options = layer.get('style', {})
    if not isinstance(options, dict) or set(options) - {
        'inner_radius', 'start_angle', 'sweep', 'labels', 'label_box', 'label_overflow'
    }:
        raise ValueError(f'{context}: pie layer style accepts inner_radius, start_angle, sweep, labels, '
                         'label_box and label_overflow')
    if style[0] in WEB_FAMILIES:
        if styles is None:
            from .core_assets import load_styles
            from .utils.pathing import resolve_project_path

            styles = load_styles(resolve_project_path)
        try:
            _, _, card = resolve_style_bundle_payload(styles, style)
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{context}: could not load pie card {style!r}') from exc
        options = {**card['Style']['pie'], **options}
    radius = options.get('inner_radius', 0)
    if type(radius) not in (int, float) or not 0 <= radius < 1:
        raise ValueError(f'{context}: style.inner_radius must be a finite number in [0, 1)')
    start = options.get('start_angle', 90)
    if type(start) not in (int, float) or (isinstance(start, float) and not isfinite(start)):
        raise ValueError(f'{context}: style.start_angle must be finite')
    start = float(start % 360)
    sweep = options.get('sweep', 360)
    if type(sweep) not in (int, float) or not 0 < sweep <= 360 or start - sweep == start:
        raise ValueError(f'{context}: style.sweep must be a representable angle in (0, 360] degrees')
    labels = options.get('labels', 'legend')
    if labels not in ('legend', 'inside', 'none'):
        raise ValueError(f'{context}: style.labels must be legend, inside or none')
    label_box = options.get('label_box', style[0] not in WEB_FAMILIES)
    if not isinstance(label_box, bool):
        raise ValueError(f'{context}: style.label_box must be a boolean')
    label_overflow = options.get('label_overflow', 'show' if style[0] in WEB_FAMILIES else 'hide')
    if label_overflow not in ('show', 'hide'):
        raise ValueError(f'{context}: style.label_overflow must be show or hide')
    if label_overflow == 'show' and style[0] not in WEB_FAMILIES:
        raise ValueError(f'{context}: style.label_overflow: show requires a Web pie card')
    output = config.get('output')
    interaction = output.get('interaction', False) if isinstance(output, dict) else False
    if not isinstance(interaction, bool):
        raise ValueError(f'{context}: output.interaction must be a boolean')
    series = layer.get('name')
    if interaction and (not isinstance(series, str) or not series.strip() or 'id' not in coordinates):
        raise ValueError(f'{context}: output.interaction requires a layer name and coordinates.id')
    return PieInput(context, dataset, coordinates['label'], coordinates['value'], float(radius), start,
                    float(sweep), labels, label_box, label_overflow, coordinates.get('id'), coordinates.get('color'),
                    series or 'pie', interaction)


def load_pie_slices(spec, *, base_dir):
    """Project literal CSV columns without changing other readers of the dataset."""
    from .data_access import _NullLogger
    from .data_loader import DataSet

    loader = DataSet()
    loader.logger = _NullLogger()
    try:
        loader.setinfo(spec.dataset, base_dir, eager=False)
        if not Path(loader.path).is_file():
            raise ValueError(f'CSV file not found: {loader.path}')
        columns = {spec.label, spec.value, spec.row_id, spec.color} - {None}
        for column in sorted(columns - set(loader.keys or ())):
            raise ValueError(f'CSV has no column {column!r}')
        # Exact header names, including any whitespace, were verified above.
        loader.required_columns = columns
        loader.literal_columns = columns
        loader.preserve_empty_strings = True
        frame = loader.load()
    except (OSError, ValueError) as exc:
        raise ValueError(f'{spec.context}: {exc}') from exc

    positive = []
    ids = frame[spec.row_id] if spec.row_id is not None else [None] * len(frame)
    colors = frame[spec.color] if spec.color is not None else [None] * len(frame)
    if spec.color is not None:
        from matplotlib.colors import is_color_like
    seen_ids = set()
    for row, (label, raw, row_id, color) in enumerate(zip(frame[spec.label], frame[spec.value], ids, colors), start=1):
        value_context = f'{spec.context}, column {spec.value!r}, CSV record {row}'
        if not raw.strip():
            raise ValueError(f'{value_context}: value is blank')
        try:
            value = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError(f'{value_context}: expected a number, got {raw!r}') from exc
        if not value.is_finite():
            raise ValueError(f'{value_context}: non-finite value {raw!r}')
        if value < 0:
            raise ValueError(f'{value_context}: negative value {raw!r}')
        if not label.strip():
            raise ValueError(f'{spec.context}, column {spec.label!r}, CSV record {row}: label is blank')
        if row_id is not None:
            id_context = f'{spec.context}, column {spec.row_id!r}, CSV record {row}'
            if not row_id.strip():
                raise ValueError(f'{id_context}: row ID is blank')
            if row_id in seen_ids:
                raise ValueError(f'{id_context}: duplicate row ID {row_id!r}')
            seen_ids.add(row_id)
        if color is not None and not is_color_like(color):
            raise ValueError(f'{spec.context}, column {spec.color!r}, CSV record {row}: invalid color {color!r}')
        if value > 0:
            positive.append((row, label, value, row_id, color))

    if not positive:
        raise ValueError(f'{spec.context}, column {spec.value!r}: total is zero')
    scale = max(record[2] for record in positive)
    scaled = [float(record[2] / scale) for record in positive]
    total = fsum(scaled)
    return [PieSlice(row, label, value / total, row_id, color)
            for (row, label, _, row_id, color), value in zip(positive, scaled)]
