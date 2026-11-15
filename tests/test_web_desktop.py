"""Exercise the desktop web contract through the CLI and exported SVG."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'Example' / 'web'
SVG = {'svg': 'http://www.w3.org/2000/svg'}


def cli(directory, *args, ok=True):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND='Agg',
               JARVIS_HOME=str(directory / 'registry'))
    process = subprocess.run(
        [sys.executable, '-c', 'from jarvisplot.client import main; raise SystemExit(main())', *args],
        cwd=directory, env=env, text=True, capture_output=True, check=False,
    )
    assert (process.returncode == 0) == ok, process.stdout + process.stderr
    return process.stdout


def sidecar(figures, name):
    return json.loads((figures / f'{name}.interaction.json').read_text())


def svg_root(figures, name):
    return ET.parse(figures / f'{name}.svg').getroot()


def css_bounds(box):
    return np.array(box) * (96 / 72)


@pytest.fixture(scope='module')
def desktop(tmp_path_factory):
    root = tmp_path_factory.mktemp('beefcot-desktop')
    target = root / 'desktop'
    shutil.copytree(WEB / 'desktop', target, ignore=shutil.ignore_patterns('figures', '.cache'))
    report = json.loads(cli(target, 'doctor', 'plots.yaml', '--json'))
    assert report['ok'], report['diagnostics']
    cli(target, 'plots.yaml')
    return target


def test_desktop_web_exports(desktop):
    figures = desktop / 'figures'
    widths = {'profit': 1232, 'profit_right_only': 1232, 'constant_lines': 608,
              'cut_weights': 1232, 'cut_weights_zoom': 1232, 'stacked_columns': 608,
              'heatmap': 1232, 'heatmap_two_up': 608, 'heatmap_zoom': 608,
              'heatmap_zero': 608, 'heatmap_cells': 608, 'bubble': 608, 'bubble_full': 1232,
              'half_ring_a': 400, 'half_ring_b': 400, 'half_ring_c': 400}
    for name, width in widths.items():
        payload = sidecar(figures, name)
        box = [float(value) for value in svg_root(figures, name).attrib['viewBox'].split()]
        assert box == pytest.approx(payload['view_box'])
        assert css_bounds(box)[2] == pytest.approx(width)
        media_box = re.search(rb'/MediaBox\s*\[([^]]+)\]', (figures / f'{name}.pdf').read_bytes())[1]
        assert [float(value) for value in media_box.split()] == pytest.approx(box)
        for suffix in ('png', 'jpeg'):
            with Image.open(figures / f'{name}.{suffix}') as image:
                assert image.size == (width, round(css_bounds(box)[3]))

    for name in ('profit', 'profit_right_only', 'cut_weights', 'cut_weights_zoom', 'heatmap', 'bubble_full'):
        x, _, width, _ = css_bounds(sidecar(figures, name)['axes']['ax']['bounds'])
        assert (x, x + width) == pytest.approx((104, 1128))
    assert sidecar(figures, 'cut_weights')['view_box'][3] > sidecar(figures, 'profit')['view_box'][3]
    assert (figures / 'cut_weights.svg').read_text().count('Purchase price (AUD/kg)') == 1

    catalogue = json.loads(cli(desktop, 'cap', 'styles', '--json'))['data']['styles']
    for item in catalogue:
        family = item['bundle']
        if not family.startswith('web'):
            assert 'secondary_y' not in item and 'web_grids' not in item
            continue
        width = {'web1x1': 1232, 'web2x1': 608, 'web3x1': 400, 'web4x1': 296, 'web6x1': 192}[family]
        grid = item['web_grids']['beefcot']
        assert grid['css_width_px'] == grid['size_px'][0] == width
        assert grid['page_inset_px'] == 104 and grid['column_gap_px'] == 16
        if item['token'] == 'rect':
            assert item['secondary_y']['axis'] == 'ax_right'
        if item['token'] == 'rectcmap':
            assert item['axes'] == ['ax', 'axc']
            assert item['native_colorbar_methods'] == ['imshow', 'scatter']


def test_shared_transforms_and_stable_ids(desktop, tmp_path):
    figures = desktop / 'figures'
    dual = sidecar(figures, 'profit')
    left, right = (dual['axes'][name] for name in ('ax', 'ax_right'))
    assert left['bounds'] == right['bounds']
    assert left['xlim'] == right['xlim']
    assert left['ylim'] == [-10000, 70000] and right['ylim'] == [-2, 10]
    assert right['shared_x'] == 'ax'
    by_series = {}
    for mark in dual['marks']:
        by_series.setdefault(mark['series'], []).append(mark)
        values = mark['values']
        transform = np.array(dual['axes'][mark['axes']]['data_to_svg'])
        assert mark['svg_point'] == pytest.approx(transform @ [values['x'], values['y'], 1])
    assert list(by_series) == ['total_profit', 'profit_per_kg']
    for total, rate in zip(*by_series.values()):
        assert total['row_id'] == rate['row_id']
        assert total['svg_point'][0] == pytest.approx(rate['svg_point'][0])
    assert [m['row_id'] for m in by_series['total_profit']] == ['optimized', 'random', 'loss']
    assert [m['values']['y'] for m in by_series['total_profit']] == [62000, 58000, -1200]
    assert [m['values']['y'] for m in by_series['profit_per_kg']] == [8.4, 7.9, -0.2]
    hidden = sidecar(figures, 'profit_right_only')
    assert hidden['axes'] == dual['axes']
    assert hidden['marks'] == by_series['profit_per_kg']

    constants = sidecar(figures, 'constant_lines')
    for axis, value in [('ax', 0), ('ax_right', 4)]:
        low, high = constants['axes'][axis]['ylim']
        assert low < value < high
    bars = sidecar(figures, 'cut_weights')['marks']
    assert len(bars) == 6 and all(' Q ' in mark['hit_region']['d'] for mark in bars)
    assert {mark['values']['y'] for mark in bars if mark['axes'] == 'ax_right'} == {6.4, 4.9, 3.5}
    zoom = sidecar(figures, 'cut_weights_zoom')
    assert zoom['axes']['ax']['xlim'] == zoom['axes']['ax_right']['xlim'] == [-0.4, 1.4]
    assert {mark['row_id'] for mark in zoom['marks']} == {'striploin', 'brisket'}
    stacked = {(mark['series'], mark['row_id']): mark['hit_region']['d']
               for mark in sidecar(figures, 'stacked_columns')['marks']}
    assert ' Q ' not in stacked['base', 'stack']
    assert ' Q ' not in stacked['square', 'square']
    assert ' Q ' in stacked['base', 'negative']
    assert ' Q ' in stacked['top', 'stack']

    config = yaml.safe_load((desktop / 'plots.yaml').read_text())
    config['Figures'] = [config['Figures'][1]]
    config['DataSet'] = config['DataSet'][:1]
    config['output']['dpi'] = 192
    rows = (desktop / 'runs.csv').read_text().splitlines()
    (tmp_path / 'runs.csv').write_text('\n'.join([rows[0], *reversed(rows[1:])]) + '\n')
    (tmp_path / 'plots.yaml').write_text(yaml.safe_dump(config))
    cli(tmp_path, 'plots.yaml')
    reordered = sidecar(tmp_path / 'figures', 'profit_right_only')
    assert reordered['axes'] == hidden['axes'] and reordered['marks'] == hidden['marks']
    with Image.open(tmp_path / 'figures/profit_right_only.png') as image:
        assert image.width == 2464


def test_native_color_and_clipped_hit_shapes(desktop):
    figures = desktop / 'figures'
    normal = sidecar(figures, 'heatmap_two_up')
    zoom = sidecar(figures, 'heatmap_zoom')
    mesh = sidecar(figures, 'heatmap_cells')
    assert normal['axes']['axc']['ylim'] == zoom['axes']['axc']['ylim'] == [-70, 70]
    assert [(mark['row_id'], mark['values']['z']) for mark in normal['marks']] == [
        ('negative', -70), ('zero', 0), ('isolated', 34)]
    assert [(mark['row_id'], mark['id']) for mark in zoom['marks']] == [
        (mark['row_id'], mark['id']) for mark in normal['marks'][:2]]
    assert all(mark['hit_region']['clip_bounds'] == zoom['axes']['ax']['bounds'] for mark in zoom['marks'])
    assert {mark['row_id']: ' Q ' in mark['hit_region']['d'] for mark in mesh['marks']} == {
        'negative': False, 'zero': False, 'isolated': True}
    assert {mark['values']['z'] for mark in sidecar(figures, 'heatmap_zero')['marks']} == {0}
    assert sidecar(figures, 'heatmap_zero')['axes']['axc']['ylim'] == [-0.5, 0.5]
    bubble = sidecar(figures, 'bubble')
    assert {mark['values']['z'] for mark in bubble['marks']} == {77, 98, 144}
    assert {mark['values']['size'] for mark in bubble['marks']} == {77, 98, 144}
    for name, payload in (('heatmap_zoom', zoom), ('bubble', bubble), ('heatmap_cells', mesh)):
        root = svg_root(figures, name)
        paths = {node.attrib['id']: node for node in root.findall('.//svg:path', SVG) if 'id' in node.attrib}
        for mark in payload['marks']:
            target = paths[mark['id']]
            assert target.attrib['d'] == mark['hit_region']['d']
            assert target.attrib['tabindex'] == '0'
            assert mark['row_id'] in target.find('svg:title', SVG).text
            if 'clip_bounds' in mark['hit_region']:
                assert target.attrib['clip-path'].startswith('url(#jp-hit-clip-')
            left, top, w, h = payload['axes'][mark['axes']]['bounds']
            sx, sy = mark['label_anchor']
            assert left <= sx <= left + w and top <= sy <= top + h

    axes = normal['axes']
    bar_x, bar_y, bar_w, bar_h = css_bounds(axes['axc']['bounds'])
    plot_x, plot_y, plot_w, plot_h = css_bounds(axes['ax']['bounds'])
    for extension, tolerance in (('png', 3), ('jpeg', 12)):
        with Image.open(figures / f'heatmap_two_up.{extension}') as raw:
            image = raw.convert('RGB')
            zero = image.getpixel((round(plot_x + plot_w * 0.375), round(plot_y + plot_h / 2)))
            ramp = image.getpixel((round(bar_x + bar_w / 2), round(bar_y + bar_h / 2)))
            empty = image.getpixel((round(plot_x + plot_w * 0.625), round(plot_y + plot_h / 2)))
            assert np.max(np.abs(np.array(zero) - ramp)) <= tolerance
            assert np.max(np.abs(np.array(empty) - [243, 240, 232])) <= tolerance


def test_doctor_reports_axis_and_layer_errors(desktop, tmp_path):
    config = yaml.safe_load((desktop / 'plots.yaml').read_text())
    config['DataSet'] = config['DataSet'][:1]
    config['Figures'] = config['Figures'][:1]
    config['Figures'][0]['layers'][1]['axes'] = 'nonexistent_axis'
    shutil.copy(desktop / 'runs.csv', tmp_path)
    file = tmp_path / 'invalid.yaml'
    file.write_text(yaml.safe_dump(config))
    report = json.loads(cli(tmp_path, 'doctor', file.name, '--json', ok=False))
    assert any('profit_per_kg' in d['message'] and 'nonexistent_axis' in d['message'] for d in report['diagnostics'])
    config['Figures'][0]['layers'][1]['axes'] = 'ax_right'
    config['Figures'][0]['frame']['ax_right']['ticks']['x'] = {'positions': [0]}
    file.write_text(yaml.safe_dump(config))
    report = json.loads(cli(tmp_path, 'doctor', file.name, '--json', ok=False))
    assert any('ax_right' in d['message'] and 'Y ticks' in d['message'] for d in report['diagnostics'])
