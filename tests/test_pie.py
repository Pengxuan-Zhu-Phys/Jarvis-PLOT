"""Native pie geometry, literal CSV input and export coverage."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree

from PIL import Image
import pytest
import yaml

from jarvisplot.dryrun_runtime import dryrun_config
from jarvisplot.pie_contract import load_pie_slices, pie_input


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'Example' / 'pie'


def config():
    return yaml.safe_load((EXAMPLE / 'plot.yaml').read_text())


def test_literal_columns_and_extreme_shares(tmp_path):
    from jarvisplot.data_loader import DataSet

    cfg = config()
    figure = cfg['Figures'][0]
    figure['layers'][0]['coordinates'] = {'label': ' Cut / code ', 'value': 'weight (kg)'}
    path = tmp_path / 'products.csv'
    path.write_text(' Cut / code ,weight (kg),ordinary\n'
                    '001,1e308,1\nNA,1e308,2\n$5$,1e-400,3\n001,1e-400,4\nskip,-0.0,5\n')
    slices = load_pie_slices(pie_input(figure, cfg), base_dir=tmp_path)
    assert [item.legend_label for item in slices] == [
        '001 (50.0%)', 'NA (50.0%)', '$5$ (<0.1%)', '001 (<0.1%)',
    ]
    ordinary = DataSet()
    ordinary.setinfo(cfg['DataSet'][0], tmp_path, eager=False)
    frame = ordinary.load()
    assert frame[' Cut / code '].isna().tolist() == [False, True, False, False, False]
    assert frame['ordinary'].tolist() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize('rows, error', [
    ('Good,1\nLoss,-2\n', 'CSV record 2: negative value'),
    ('Good,1\nLoss,-1e-400\n', 'CSV record 2: negative value'),
    ('NaN,NaN\n', 'CSV record 1: non-finite value'),
    ('Infinite,inf\n', 'CSV record 1: non-finite value'),
    ('Infinite,-inf\n', 'CSV record 1: non-finite value'),
    ('Blank,\n', 'CSV record 1: value is blank'),
    ('Invalid,abc\n', 'CSV record 1: expected a number'),
    ('Zero,0\n', 'total is zero'),
    ('', 'total is zero'),
])
def test_doctor_checks_pie_values(tmp_path, rows, error):
    cfg = config()
    cfg['Figures'] = cfg['Figures'][:1]
    (tmp_path / 'products.csv').write_text('product,product_kg\n' + rows)
    report, bag = dryrun_config(cfg, base_dir=str(tmp_path))
    assert report['ok'] is False
    diagnostic = next(d for d in bag if d.code == 'JP-PIE-002')
    assert error in diagnostic.message
    assert "dataset 'products', column 'product_kg'" in diagnostic.message


def test_pie_artists_and_legend_bounds(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import RendererAgg

    from jarvisplot.Figure.figure import Figure
    from jarvisplot.data_access import _NullLogger

    cfg = config()
    cfg['output'] = {'dir': str(tmp_path), 'formats': []}
    figure = deepcopy(cfg['Figures'][1])
    long_label = ('Pasture finished beef cut from the selected product catalogue '
                  'with a descriptive label that needs more than one line')
    (tmp_path / 'products.csv').write_text(f'product,product_kg\n{long_label},30\nZero,0\n$5$,60\nEnd,10\n')
    card = ROOT / 'jarvisplot' / 'cards' / 'pie' / 'swiss_column.json'

    def render(info):
        fig = Figure()
        fig.logger = _NullLogger()
        fig._yaml_dir = str(tmp_path)
        fig.config = cfg
        fig.jpstyles = {'pie': {'swiss_column': json.loads(card.read_text())}}
        assert fig.from_dict(info), fig._setup_error
        fig.render()
        plt.close(fig.fig)
        return fig

    fig = render(figure)
    ax = fig.ax.ax
    assert [wedge.theta2 - wedge.theta1 for wedge in ax.patches] == pytest.approx([108, 216, 36])
    assert ax.patches[0].theta2 == 90
    assert ax.patches[-1].theta1 == -270
    assert [wedge.width for wedge in ax.patches] == pytest.approx([0.45] * 3)
    legend = ax.get_legend()
    assert '\n' in legend.get_texts()[0].get_text()
    assert legend.get_texts()[1].get_text() == '$5$ (60.0%)'
    assert not legend.get_texts()[1].get_parse_math()
    assert fig.fig.get_figwidth() * 25.4 == pytest.approx(82.5)
    renderer = RendererAgg(int(fig.fig.bbox.width), int(fig.fig.bbox.height), fig.fig.dpi)
    circle = ax.get_window_extent(renderer)
    assert circle.width == pytest.approx(circle.height)
    assert circle.width * 25.4 / fig.fig.dpi == pytest.approx(39.25)
    assert legend.get_window_extent(renderer).ymax < circle.ymin
    assert ax.texts[0].get_window_extent(renderer).ymin > circle.ymax

    figure['frame']['ax']['legend'] = False
    (tmp_path / 'products.csv').write_text('product,product_kg\nOnly,1\n')
    fig2 = render(figure)
    assert fig2.ax.ax.get_legend() is None
    assert fig2.fig.get_figheight() < fig.fig.get_figheight()
    wedge, = fig2.ax.ax.patches
    assert wedge.theta2 - wedge.theta1 == 360


def test_pie_cli_exports_and_fails_on_negative_data(tmp_path):
    for name in ('plot.yaml', 'products.csv'):
        shutil.copy(EXAMPLE / name, tmp_path)
    env = dict(os.environ, JARVIS_HOME=str(tmp_path / 'registry'), MPLBACKEND='Agg', PYTHONPATH=str(ROOT))

    def cli(*args):
        return subprocess.run(
            [sys.executable, '-c', 'from jarvisplot.client import main; raise SystemExit(main())', *args],
            cwd=tmp_path, env=env, text=True, capture_output=True, check=False,
        )

    report = cli('doctor', 'plot.yaml', '--json')
    assert report.returncode == 0, report.stderr + report.stdout
    assert json.loads(report.stdout)['ok'] is True
    result = cli('plot.yaml')
    assert result.returncode == 0, result.stdout + result.stderr
    sizes = {}
    for name in ('cut_weights_pie', 'cut_weights_donut'):
        path = tmp_path / 'figures' / f'{name}.svg'
        assert 'pie-canvas-border' not in path.read_text()
        svg = ElementTree.parse(path).getroot()
        sizes[name] = (svg.attrib['width'], svg.attrib['height'])
        assert float(svg.attrib['width'].removesuffix('pt')) * 25.4 / 72 == pytest.approx(82.5)
        with Image.open(tmp_path / 'figures' / f'{name}.png') as image:
            assert abs(image.width - 82.5 / 25.4 * 300) < 1
            center = image.convert('RGB').getpixel((image.width // 2, image.height // 2))
            assert (center == (255, 255, 255)) == name.endswith('donut')

    cfg = config()
    cfg['Figures'].append(dict(cfg['Figures'][0], name='cut_weights_debug_off', debug=False))
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(cfg))
    debug = cli('plot.yaml', '--debug')
    assert debug.returncode == 0, debug.stdout + debug.stderr
    for name, size in sizes.items():
        path = tmp_path / 'figures' / f'{name}.svg'
        svg = ElementTree.parse(path).getroot()
        assert (svg.attrib['width'], svg.attrib['height']) == size
        markup = path.read_text()
        assert 'id="design-line-v-' not in markup
        assert markup.count('id="pie-grid-') == 13
        assert '#ff3fa4' in markup
        assert 'Outer Ø 39.25 mm' in markup
        assert 'Canvas 82.50 ×' in markup
        assert ('Inner Ø 21.59 mm' in markup) == name.endswith('donut')
    assert 'pie-canvas-border' not in (tmp_path / 'figures' / 'cut_weights_debug_off.svg').read_text()

    design = cli('plot.yaml', '--design')
    assert design.returncode == 0, design.stdout + design.stderr
    for name, size in sizes.items():
        path = tmp_path / 'figures' / f'{name}.svg'
        svg = ElementTree.parse(path).getroot()
        assert (svg.attrib['width'], svg.attrib['height']) == size
        markup = path.read_text()
        assert markup.count('id="design-line-v-') == 13
        assert 'Outer Ø' not in markup
    off = (tmp_path / 'figures' / 'cut_weights_debug_off.svg').read_text()
    assert off.count('id="design-line-v-') == 13
    assert 'pie-canvas-border' not in off

    combined = cli('plot.yaml', '--debug', '--design')
    assert combined.returncode == 0, combined.stdout + combined.stderr
    markup = (tmp_path / 'figures' / 'cut_weights_pie.svg').read_text()
    assert markup.count('id="design-line-v-') == 13
    assert 'id="pie-grid-' not in markup
    assert 'Outer Ø 39.25 mm' in markup

    (tmp_path / 'products.csv').write_text('product,product_kg\nLoss,-1\n')
    failed = cli('plot.yaml')
    assert failed.returncode != 0
    assert 'CSV record 1: negative value' in failed.stdout + failed.stderr
