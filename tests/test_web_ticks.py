"""Readability, bin placement and authored tick priority on real Web renders."""
from copy import deepcopy
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from PIL import Image
import pytest
import yaml
from xml.etree import ElementTree as ET

from jarvisplot.core import JarvisPLOT
from jarvisplot.Figure.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'Example/web/ticks'


@pytest.fixture(scope='module')
def rendered(tmp_path_factory):
    path = tmp_path_factory.mktemp('web-ticks')
    cfg = yaml.safe_load((EXAMPLE / 'plots.yaml').read_text())
    cfg['DataSet'][0]['path'] = str(EXAMPLE / 'samples.csv')
    original = deepcopy(cfg['Figures'][0])
    sidebar = deepcopy(original)
    sidebar.update(name='full-right-legend', style=['web1x1', 'rect'], web_layout='right_legend')
    cfg['Figures'].append(sidebar)
    for grid in ('beefcot', 'beefcot_report'):
        manual = deepcopy(original)
        manual.update(name=f'manual-{grid}', web_grid=grid)
        manual['frame']['ax']['ticks'] = {
            'x': {'positions': [100, 173, 250], 'labels': ['Start', 'Mid', 'End']},
            'y': {'positions': [0, 1.5, 4], 'format': '{x:.1f}'},
            'both': {'length': 6, 'width': 1.5}, 'minor': {'length': 1.25},
        }
        cfg['Figures'].append(manual)
        formatted = deepcopy(original)
        formatted.update(name=f'formatted-{grid}', web_grid=grid)
        formatted['frame']['ax']['ticks'] = {'x': {'format': '{x:.1f} kg'}}
        cfg['Figures'].append(formatted)
        categorical = deepcopy(original)
        categorical.update(name=f'category-{grid}', web_grid=grid)
        categorical['frame']['ax']['xlim'] = [-.5, 9.5]
        categorical['layers'] = [{'name': 'categories', 'axes': 'ax', 'method': 'bar',
                                  'coordinates': {'x': [f'Product {i}' for i in range(10)],
                                                  'height': list(range(10))}}]
        cfg['Figures'].append(categorical)
        side = deepcopy(original)
        side.update(name=f'side-{grid}', web_grid=grid)
        cfg['Figures'].append(side)
    for mode in ('density', 'weighted'):
        figure = deepcopy(original)
        figure['name'] = mode
        figure['frame']['ax']['labels']['y'] = mode.capitalize()
        if mode == 'density':
            figure['layers'][0]['style']['density'] = True
        else:
            figure['layers'][0]['coordinates']['weights'] = {'expr': 'side_weight * 0 + .25'}
        cfg['Figures'].append(figure)
    logarithmic = deepcopy(cfg['Figures'][6])
    logarithmic.update(name='logarithmic')
    logarithmic['frame']['ax'].update(xscale='log', xlim=[1, 1000])
    logarithmic['layers'][0]['coordinates']['x'] = {'expr': 'signal + 1'}
    cfg['Figures'].append(logarithmic)
    rounded = deepcopy(cfg['Figures'][6])
    rounded['name'] = 'rounded-format'
    rounded['frame']['ax'].update(xlim=[0, 1], ticks={'x': {'format': '{x:.0f}'}})
    rounded['layers'][0]['coordinates']['x'] = {'expr': 'signal / 100'}
    cfg['Figures'].append(rounded)
    dense = deepcopy(original)
    dense['name'] = 'dense-boundaries'
    dense['layers'][0]['style']['bins'] = np.linspace(100, 250, 1001).tolist()
    cfg['Figures'].append(dense)
    cfg['output'].update(dir=str(path / 'figures'))
    file = path / 'plots.yaml'
    file.write_text(yaml.safe_dump(cfg))
    figures = {}
    save = Figure.savefig
    def capture(figure, *args, **kwargs):
        result = save(figure, *args, **kwargs)
        figures[figure.name] = figure
        return result
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('JARVIS_HOME', str(path / 'registry'))
        patch.setattr(Figure, 'savefig', capture)
        try:
            JarvisPLOT(argv=[str(file)]).init()
        except SystemExit as exc:
            assert exc.code in (None, 0)
    assert len(figures) == len(cfg['Figures'])
    return figures, path / 'figures'


def labels(figure, direction='x'):
    ax = figure.ax.ax
    low, high = sorted(ax.get_xlim() if direction == 'x' else ax.get_ylim())
    ticks = ax.xaxis.get_major_ticks() if direction == 'x' else ax.yaxis.get_major_ticks()
    return [tick.label1 for tick in ticks if low <= tick.get_loc() <= high
            and tick.label1.get_visible() and tick.label1.get_text()]


def assert_readable(figure, direction='x'):
    canvas = FigureCanvasAgg(figure.fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    texts = labels(figure, direction)
    boxes = [text.get_window_extent(renderer) for text in texts]
    scale = 96 / figure.fig.dpi
    for box in boxes:
        assert box.xmin >= -.5 and box.xmax <= figure.fig.bbox.width + .5
        assert box.ymin >= -.5 and box.ymax <= figure.fig.bbox.height + .5
    index = 0 if direction == 'x' else 1
    boxes.sort(key=lambda box: box.min[index])
    assert all((b.min[index] - a.max[index]) * scale >= 6 - .1 for a, b in zip(boxes, boxes[1:]))
    assert len({text.get_text() for text in texts}) == len(texts)
    for text in texts:
        box = text.get_window_extent(renderer)
        point = figure.ax.ax.transData.transform((text.get_position()[0], 0)) if direction == 'x' else figure.ax.ax.transData.transform((0, text.get_position()[1]))
        assert abs((box.min[index] + box.max[index]) / 2 - point[index]) * scale < .5


def test_histogram_boundary_labels_and_landing_points(rendered):
    figures, _ = rendered
    side = figures['side-weight-272']
    assert [text.get_text() for text in labels(side)] == ['100', '150', '200', '250']
    assert side.ax.ax.get_xticks(minor=True) == pytest.approx([110, 120, 130, 140, 160, 170, 180, 190, 210, 220, 230, 240])
    p8 = figures['p8-272']
    assert [text.get_text() for text in labels(p8)] == ['0', '8', '16', '24', '32', '40']
    for figure in (side, p8, figures['side-weight-560'], figures['p8-560']):
        assert_readable(figure)
        assert_readable(figure, 'y')
        assert all(float(text.get_text().replace('\N{MINUS SIGN}', '-')).is_integer() for text in labels(figure, 'y'))
        tick = figure.ax.ax.xaxis.get_major_ticks()[0]
        assert tick.tick1line.get_markersize() * 96 / 72 == pytest.approx(5)
        assert tick.tick1line.get_markeredgewidth() * 96 / 72 == pytest.approx(1)
    assert side.ax.ax.xaxis.get_minor_ticks()[0].tick1line.get_markersize() * 96 / 72 == pytest.approx(2.5)
    for grid in ('beefcot', 'beefcot_report'):
        figure = figures[f'side-{grid}']
        assert [text.get_text() for text in labels(figure)] == ['100', '150', '200', '250']
        assert_readable(figure)
    sidebar = figures['full-right-legend']
    assert_readable(sidebar)
    box = sidebar.ax.ax.bbox
    assert np.array([box.xmin, box.xmax]) * 96 / sidebar.fig.dpi == pytest.approx([96, 944])


def test_unequal_edges_keep_native_bin_widths_and_counts(rendered):
    figures, output = rendered
    for name in ('unequal-272', 'unequal-560'):
        figure = figures[name]
        ax = figure.ax.ax
        union = np.sort(np.concatenate((ax.get_xticks(), ax.get_xticks(minor=True))))
        assert union == pytest.approx([200, 250, 300, 325, 350, 400, 500])
        points = ax.transData.transform([[200, 0], [250, 0], [300, 0], [325, 0]])[:, 0]
        assert (points[3] - points[2]) / (points[1] - points[0]) == pytest.approx(.5)
        assert_readable(figure)
        data = json.loads((output / f'{name}.interaction.json').read_text())
        assert [b['count'] for b in data['histograms'][0]['bins']] == [1, 3, 5, 8, 5, 2]
        assert ax.get_xlim() == (200, 500)


def test_continuous_decimal_and_count_axes(rendered):
    figures, _ = rendered
    small, large = (figures[f'continuous-{width}'] for width in (272, 560))
    assert len(labels(large)) > len(labels(small))
    for name in ('continuous-272', 'continuous-560', 'decimals-272', 'density', 'weighted'):
        figure = figures[name]
        assert_readable(figure)
        assert_readable(figure, 'y')
        assert not any(text.get_text() in ('-0', '\N{MINUS SIGN}0', '-0.0', '\N{MINUS SIGN}0.0') for text in labels(figure))
    for name in ('density', 'weighted'):
        assert any(not float(text.get_text()).is_integer() for text in labels(figures[name], 'y'))
    decimals = [text.get_position()[0] for text in labels(figures['decimals-272'])]
    assert decimals[0] == pytest.approx(-.0003)
    assert decimals[-1] == pytest.approx(.0005)
    assert 0 in decimals
    # A view between integer counts must not invent fractional count labels.
    from jarvisplot.Figure.web_ticks import _select

    figure = figures['side-weight-272']
    canvas = FigureCanvasAgg(figure.fig)
    canvas.draw()
    values, _ = _select(figure.ax.ax, 'y', .1, .9, None, True, None, canvas.get_renderer())
    assert not len(values)


@pytest.mark.parametrize('grid', ['beefcot', 'beefcot_report'])
def test_explicit_positions_names_format_and_style_take_priority(rendered, grid):
    figures, _ = rendered
    figure = figures[f'manual-{grid}']
    assert figure.ax.ax.get_xticks() == pytest.approx([100, 173, 250])
    assert [text.get_text() for text in labels(figure)] == ['Start', 'Mid', 'End']
    assert figure.ax.ax.get_yticks() == pytest.approx([0, 1.5, 4])
    assert [tick.label1.get_text() for tick in figure.ax.ax.yaxis.get_major_ticks()] == ['0.0', '1.5', '4.0']
    tick = figure.ax.ax.xaxis.get_major_ticks()[0]
    assert tick.tick1line.get_markersize() == 6
    assert tick.tick1line.get_markeredgewidth() == 1.5
    formatted = figures[f'formatted-{grid}']
    assert all(text.get_text() == f'{text.get_position()[0]:.1f} kg' for text in labels(formatted))
    assert_readable(formatted)


def test_categories_and_logarithms_keep_their_native_positions(rendered):
    figures, _ = rendered
    for grid in ('beefcot', 'beefcot_report'):
        figure = figures[f'category-{grid}']
        assert figure.ax.ax.get_xticks() == pytest.approx(range(10))
        assert [text.get_text() for text in labels(figure)] == [f'Product {i}' for i in range(10)]
        assert all(float(text.get_text()).is_integer() for text in labels(figure, 'y'))
    figure = figures['logarithmic']
    assert [text.get_position()[0] for text in labels(figure)] == [1, 10, 100, 1000]
    assert figure.ax.ax.get_xscale() == 'log'
    assert_readable(figure)
    assert [text.get_text() for text in labels(figures['rounded-format'])] == ['0', '1']


def test_dense_short_ticks_are_thinned_in_css_pixels(rendered):
    figures, _ = rendered
    ax = figures['dense-boundaries'].ax.ax
    positions = np.sort(np.concatenate((ax.get_xticks(), ax.get_xticks(minor=True))))
    pixels = ax.transData.transform(np.column_stack((positions, np.zeros(len(positions)))))[:, 0] * 96 / ax.figure.dpi
    assert np.diff(pixels).min() >= 4 - .1
    assert len(positions) < 1001


def test_export_widths_and_interaction_use_final_plot(rendered):
    figures, output = rendered
    for width in (272, 560):
        name = f'side-weight-{width}'
        figure = figures[name]
        with Image.open(output / f'{name}.png') as bitmap:
            assert bitmap.width == width * 2
        data = json.loads((output / f'{name}.interaction.json').read_text())
        actual = figure.ax.ax.get_window_extent()
        factor = 72 / figure.fig.dpi
        height = figure.fig.get_figheight() * 72
        assert data['axes']['ax']['bounds'] == pytest.approx([actual.xmin * factor, height - actual.ymax * factor, actual.width * factor, actual.height * factor])
        assert data['view_box'][2] * 96 / 72 == width
        svg = ET.parse(output / f'{name}.svg').getroot()
        ns = {'s': 'http://www.w3.org/2000/svg'}
        major = [node for node in svg.findall('.//s:g', ns) if node.get('id', '').startswith('xtick_')][:len(labels(figure))]
        for group, label in zip(major, labels(figure)):
            marker = group.find('.//s:use', ns)
            actual_x = figure.ax.ax.transData.transform((label.get_position()[0], 0))[0]
            assert float(marker.get('x')) == pytest.approx(actual_x * factor, abs=1e-5)


@pytest.mark.parametrize('values,step', [([0, 2.5, 5], 2.5), ([-.0003, 0, .0005], .0003),
                                        ([-1e-7, .1, .2], .1), ([0, 5e6, 1e7], 5e6),
                                        ([1.000001, 1.000002], .000001)])
def test_numeric_precision_is_distinct_and_has_no_negative_zero(values, step):
    from jarvisplot.Figure.web_ticks import _formatters

    text = _formatters(values, step, None)
    assert len(set(text)) == len(text)
    assert [float(label.replace('\N{MINUS SIGN}', '-')) for label in text] == pytest.approx(values)
    assert all(not (label.startswith(('-', '\N{MINUS SIGN}')) and float(label.replace('\N{MINUS SIGN}', '-')) == 0) for label in text)
