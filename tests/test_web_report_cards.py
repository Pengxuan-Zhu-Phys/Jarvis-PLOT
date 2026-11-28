"""Native report-card geometry, artist fidelity and explicit count semantics."""
from copy import deepcopy
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle
import numpy as np
from PIL import Image
import pytest
import yaml

from jarvisplot.core import JarvisPLOT
from jarvisplot.Figure.figure import Figure
from jarvisplot.web_style import validate_web_figure

EXAMPLE = Path(__file__).resolve().parents[1] / 'Example/web/report-cards'


@pytest.fixture(scope='module')
def rendered(tmp_path_factory):
    path = tmp_path_factory.mktemp('report-cards')
    configs = [yaml.safe_load((EXAMPLE / name).read_text()) for name in
               ('diagnostic.yaml', 'hist-cover.yaml', 'empty-count.yaml')]
    figures = [deepcopy(cfg['Figures'][0]) for cfg in configs]
    cover = figures[1]
    for name, values in [('zero-cover', [0]), ('empty-cover', []), ('single-cover', [250])]:
        copy = deepcopy(cover)
        copy['name'] = name
        copy['layers'][0]['data'] = [{'generate': {'columns': {'weight': {'values': values}}}}]
        copy['layers'][0]['coordinates'] = {'x': {'expr': 'weight'}}
        figures.append(copy)
    ids = deepcopy(figures[0])
    ids.update(name='all-animal-ids')
    ids['frame']['ax']['ticks'] = {'y': {'positions': list(range(10)),
                                               'labels': [f'A{i:03}' for i in range(10)]}}
    ids['frame']['ax']['ylim'] = [9.5, -.5]
    figures.append(ids)
    hollow = deepcopy(figures[0])
    hollow['name'] = 'hollow-triangle'
    hollow['layers'] = [deepcopy(hollow['layers'][0])]
    hollow['layers'][0]['style'] = {'marker': '^', 'facecolor': 'none', 'edgecolor': '#626d78', 's': 20}
    figures.append(hollow)
    custom = deepcopy(cover)
    custom['name'] = 'custom-cover'
    custom['frame'].update(figure={'facecolor': '#eeeeee'}, axes={'ax': {'facecolor': '#eeeeee'}})
    custom['frame']['ax']['grid'] = {'major': {'axis': 'y', 'color': '#112233', 'linewidth': .5}}
    custom['layers'][0]['style']['color'] = '#456b86'
    figures.append(custom)
    count_x = deepcopy(cover)
    count_x['name'] = 'count-x-fractional-edges'
    count_x['frame']['ax'].update(xlim=[-.5, 2.5], ticks={'x': {'semantic': 'count'}})
    count_x['layers'][0]['style']['bins'] = [-.5, .5, 1.5, 2.5]
    figures.append(count_x)
    empty = figures[2]
    for grid in ('beefcot', 'beefcot_report'):
        for kind in ('empty', 'fractional', 'manual', 'range', 'negative-range', 'zero-upper', 'negative-only'):
            copy = deepcopy(empty)
            copy.pop('web_preset')
            copy.update(name=f'{grid}-{kind}', web_grid=grid)
            if kind == 'fractional':
                copy['frame']['ax']['ticks']['y']['semantic'] = 'continuous'
                copy['frame']['ax']['ylim'] = [0, .3]
            if kind == 'manual':
                copy['frame']['ax']['ticks']['y'].update(positions=[0, .5, 1], labels=['None', 'Half', 'One'])
            if kind == 'range':
                copy['frame']['ax']['ylim'] = [0, 3.5]
            if kind == 'negative-range':
                copy['frame']['ax']['ylim'] = [-2, 2]
            if kind == 'zero-upper':
                copy['frame']['ax']['ylim'] = [-2, 0]
            if kind == 'negative-only':
                copy['frame']['ax']['ylim'] = [-2, -1]
            figures.append(copy)
    cfg = {'DataSet': [{'name': 'samples', 'type': 'csv', 'path': str(EXAMPLE / 'samples.csv')}],
           'Figures': figures, 'output': {'dir': str(path), 'formats': ['svg', 'png'],
                                         'dpi': 192, 'interaction': True}}
    file = path / 'plots.yaml'
    file.write_text(yaml.safe_dump(cfg))
    captured = {}
    save = Figure.savefig
    def capture(fig):
        save(fig)
        captured[fig.name] = fig
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('JARVIS_HOME', str(path / 'registry'))
        patch.setattr(Figure, 'savefig', capture)
        try:
            JarvisPLOT(argv=[str(file)]).init()
        except SystemExit as exc:
            assert exc.code in (None, 0)
    assert len(captured) == len(figures)
    return captured, path


def test_fixed_cover_svg_png_and_interaction_share_css_geometry(rendered):
    figures, path = rendered
    fig = figures['yield-cover']
    assert fig.fig.get_size_inches() * 96 == pytest.approx([368, 200])
    ax = fig.ax.ax
    bounds = ax.bbox
    assert [bounds.xmin, fig.fig.bbox.height - bounds.ymax, bounds.width, bounds.height] == pytest.approx([40, 28, 312, 128])
    svg = ET.parse(path / 'yield-cover.svg').getroot()
    assert svg.get('viewBox') == '0 0 368 200'
    assert svg.get('width') == '368px'
    assert svg.find('{http://www.w3.org/2000/svg}title').text == 'yield-cover'
    assert svg.get('aria-labelledby') == 'jp-accessible-title'
    with Image.open(path / 'yield-cover.png') as image:
        assert image.size == (736, 400)
        assert image.getpixel((0, 0))[:3] == (245, 248, 244)
    data = json.loads((path / 'yield-cover.interaction.json').read_text())
    assert data['axes']['ax']['bounds'] == pytest.approx([40, 28, 312, 128])
    bins = data['histograms'][0]['bins']
    expected, _ = np.histogram([0, 200, 250, 300, 325, 350, 400, 450, 500, 500],
                               [0, 200, 250, 300, 325, 350, 400, 500])
    assert [b['count'] for b in bins] == list(expected)
    assert bins[-1]['right_closed'] and not bins[-2]['right_closed']
    assert ax.get_ylim()[0] == 0
    assert ax.patches[0].get_facecolor() == to_rgba('#35634f')
    # The native SVG is painted at 72 dpi inside one 96/72 transform. Its
    # visible rectangle must occupy the exact CSS-pixel interaction bounds.
    native = next(node for node in svg.iter() if node.tag.endswith('path')
                  and 'fill: #35634f' in node.get('style', ''))
    points = np.array([float(value) for value in re.findall(r'-?\d+(?:\.\d+)?', native.get('d'))]).reshape(-1, 2)
    assert points[:, 0].min() * 96 / 72 == pytest.approx(40, abs=1e-5)
    assert points[:, 0].max() * 96 / 72 == pytest.approx(ax.transData.transform((200, 0))[0], abs=1e-5)


@pytest.mark.parametrize('name,total', [('zero-cover', 1), ('empty-cover', 0), ('single-cover', 1)])
def test_cover_empty_zero_and_single_observation(rendered, name, total):
    figures, path = rendered
    ax = figures[name].ax.ax
    assert ax.get_ylim()[0] == 0
    if total == 0:
        assert ax.get_ylim() == (0, 1)
        assert list(ax.get_yticks()) == [0, 1]
    data = json.loads((path / f'{name}.interaction.json').read_text())
    assert len(data['histograms'][0]['bins']) == 7
    assert sum(b['count'] for b in data['histograms'][0]['bins']) == total


def test_compact_card_keeps_layer_symbols_units_and_threshold(rendered):
    figures, _ = rendered
    fig = figures['compact-diagnostic']
    assert fig.fig.get_size_inches() * 96 == pytest.approx([368, 232])
    ax = fig.ax.ax
    assert [len(c.get_offsets()) for c in ax.collections] == [6, 4]
    for collection, color, marker in zip(ax.collections, ('#35634f', '#a5422c'), ('o', 'x')):
        assert collection.get_facecolors()[0] == pytest.approx(to_rgba(color))
        native = MarkerStyle(marker)
        assert collection.get_paths()[0].vertices == pytest.approx(native.get_path().transformed(native.get_transform()).vertices)
    assert ax.lines[0].get_color() == '#985817'
    assert ax.lines[0].get_linestyle() == '--'
    assert .5 in ax.get_yticks()
    assert ax.get_xlabel() == 'Side weight [kg]'
    assert ax.xaxis.get_major_ticks()[0].label1.get_fontsize() * 96 / 72 == 12
    legend = ax.get_legend()
    for handle, artist in zip(legend.legend_handles[:2], ax.collections):
        assert handle.get_paths()[0].vertices == pytest.approx(artist.get_paths()[0].vertices)
    canvas = FigureCanvasAgg(fig.fig)
    canvas.draw()
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]:
        box = label.get_window_extent(canvas.get_renderer())
        assert box.xmin >= -.5 and box.ymin >= -.5
        assert box.xmax <= fig.fig.bbox.width + .5 and box.ymax <= fig.fig.bbox.height + .5


def test_every_animal_id_keeps_position_and_grows_in_eight_pixel_steps(rendered):
    figures, _ = rendered
    fig = figures['all-animal-ids']
    assert fig.fig.get_figheight() * 96 > 232
    assert round(fig.fig.get_figheight() * 96) % 8 == 0
    assert [label.get_text() for label in fig.ax.ax.get_yticklabels()] == [f'A{i:03}' for i in range(10)]
    assert fig.ax.ax.get_ylim() == (9.5, -.5)


def test_hollow_marker_and_business_palette_overrides_remain_native(rendered):
    figures, _ = rendered
    ax = figures['hollow-triangle'].ax.ax
    point = ax.collections[0]
    assert len(point.get_facecolors()) == 0
    assert point.get_edgecolors()[0] == pytest.approx(to_rgba('#626d78'))
    assert ax.get_legend().legend_handles[0].get_paths()[0].vertices == pytest.approx(point.get_paths()[0].vertices)
    custom = figures['custom-cover']
    assert custom.fig.get_facecolor() == to_rgba('#eeeeee')
    assert custom.ax.ax.get_facecolor() == to_rgba('#eeeeee')
    assert custom.ax.ax.patches[0].get_facecolor() == to_rgba('#456b86')
    assert custom.ax.ax.get_ygridlines()[0].get_color() == '#112233'


@pytest.mark.parametrize('grid', ['beefcot', 'beefcot_report'])
def test_explicit_per_axis_semantics_and_authored_priority(rendered, grid):
    figures, _ = rendered
    assert list(figures[f'{grid}-empty'].ax.ax.get_yticks()) == [0, 1]
    fractional = figures[f'{grid}-fractional'].ax.ax.get_yticks()
    assert any(value != round(value) for value in fractional)
    manual = figures[f'{grid}-manual'].ax.ax
    assert list(manual.get_yticks()) == [0, .5, 1]
    assert [label.get_text() for label in manual.get_yticklabels()] == ['None', 'Half', 'One']
    assert figures[f'{grid}-range'].ax.ax.get_ylim() == (0, 3.5)
    negative = figures[f'{grid}-negative-range'].ax.ax
    assert negative.get_ylim() == (-2, 2)
    assert all(value >= 0 and value == round(value) for value in negative.get_yticks())
    assert list(figures[f'{grid}-zero-upper'].ax.ax.get_yticks()) == [0]
    assert len(figures[f'{grid}-negative-only'].ax.ax.get_yticks()) == 0


def test_count_semantics_is_per_axis_even_with_fractional_bin_edges(rendered):
    figures, _ = rendered
    ax = figures['count-x-fractional-edges'].ax.ax
    assert list(ax.get_xticks()) == [0, 1, 2]
    assert ax.get_xlim() == (-.5, 2.5)
    assert [patch.get_x() for patch in ax.patches] == [-.5, .5, 1.5]


@pytest.mark.parametrize('family,variant,extra', [
    ('a4paper_2x1', 'rect', {}), ('gambit_2x1', 'rect', {}), ('web2x1', 'rect', {}),
    ('web3x1', 'pie', {}), ('web3x1', 'rect', {'web_grid': 'beefcot'}),
    ('web3x1', 'rect', {'web_vertical_fit': 'content'}),
])
def test_presets_are_explicit_and_isolated(family, variant, extra):
    with pytest.raises(ValueError, match='web_preset|web_grid'):
        validate_web_figure({'name': 'bad', 'web_grid': 'beefcot_report', 'web_preset': 'diagnostic', **extra}, family, variant)


@pytest.mark.parametrize('name', ['diagnostic.yaml', 'hist-cover.yaml', 'empty-count.yaml'])
def test_minimal_examples_pass_doctor(name):
    from jarvisplot.validation import validate_file

    _, bag = validate_file(str(EXAMPLE / name))
    assert bag.ok, [(item.path, item.message) for item in bag.errors]
    assert not bag.warnings


def test_capabilities_and_invalid_semantics_are_explicit():
    from jarvisplot.capabilities import section

    # Use the public capability payload consumed by jplot cap styles.
    entries = section('styles')
    selected = next(item for item in entries if item['style'] == ['web3x1', 'rect'])
    assert selected['web_presets']['hist_cover']['plot_bounds_px'] == [40, 28, 312, 128]
    for family, grid, semantic in [('a4paper_2x1', 'beefcot_report', 'count'),
                                    ('web3x1', 'legacy', 'count'),
                                    ('web3x1', 'beefcot_report', 'counts')]:
        with pytest.raises(ValueError, match='semantic'):
            validate_web_figure({'web_grid': grid, 'frame': {'ax': {'ticks': {'y': {'semantic': semantic}}}}}, family, 'rect')
