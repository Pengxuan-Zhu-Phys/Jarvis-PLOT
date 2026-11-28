"""Web forest strips preserve supplied coordinates on one shared target scale."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'Example' / 'forest'
SVG = {'s': 'http://www.w3.org/2000/svg'}


def command(directory, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND='Agg',
               JARVIS_HOME=str(directory / 'registry'))
    result = subprocess.run(
        [sys.executable, '-c', 'from jarvisplot.client import main; raise SystemExit(main())', *args],
        cwd=directory, env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def config():
    cfg = yaml.safe_load((EXAMPLE / 'web-rows.yaml').read_text())
    for dataset in cfg['DataSet']:
        dataset['path'] = str(EXAMPLE / dataset['path'])
    cfg['output'].update(dir='figures', formats=['svg'])
    return cfg


def root(output, relative):
    return ET.parse(output / relative).getroot()


def point_positions(svg):
    positions = {}
    for node in svg.findall('.//s:g', SVG):
        if not node.get('id', '').startswith('forest-point-'):
            continue
        marker = node.find('.//s:use', SVG)
        if marker is not None:
            point = (float(marker.get('x')), float(marker.get('y')))
        else:
            values = list(map(float, re.findall(r'-?\d+(?:\.\d+)?', node.find('s:path', SVG).get('d'))))
            point = tuple((min(values[i::2]) + max(values[i::2])) / 2 for i in (0, 1))
        positions[node.get('id')] = point
    return positions


def test_web_rows_export_exact_cells_and_shared_header(tmp_path):
    cfg = config()
    file = tmp_path / 'plots.yaml'
    file.write_text(yaml.safe_dump(cfg))
    assert json.loads(command(tmp_path, 'doctor', file.name, '--json'))['ok']
    command(tmp_path, file.name)
    output = tmp_path / 'figures'
    layout = json.loads((output / 'web-distributions.layout.json').read_text())
    web = layout['web_rows']
    assert list(web['rows']) == ['eligible', 'flagged', 'thin', 'singleton']
    assert layout['shared_domain'][1] >= 35
    assert web['view_box'] == [0, 0, 420, 24]
    header = root(output, web['header'])
    assert list(map(float, header.get('viewBox').split())) == [0, 0, 420, 36]
    assert 'Relative deviation (%)' in ''.join(header.itertext())
    assert all('sans-serif' in text.get('style', '') for text in header.findall('.//s:text', SVG))
    assert len(header.findall('.//s:text', SVG)) == 1 + len(layout['shared_ticks'])
    assert [float(text.get('x')) * 4 / 3 for text in header.findall('.//s:text', SVG)[1:]] == pytest.approx(
        [web['x_to_css'][0] * value + web['x_to_css'][1] for value in layout['shared_ticks']], abs=1e-5)
    assert not point_positions(header)
    rows = {row['row']: row for row in layout['rows']}
    for key, filename in web['rows'].items():
        svg = root(output, filename)
        assert svg.get('overflow') == 'hidden'
        assert list(map(float, svg.get('viewBox').split())) == web['view_box']
        assert float(svg.attrib['width'].removesuffix('pt')) * 4 / 3 == pytest.approx(560)
        assert float(svg.attrib['height'].removesuffix('pt')) * 4 / 3 == pytest.approx(32)
        assert not svg.findall('.//s:text', SVG)
        points = point_positions(svg)
        assert len(points) == len(rows[key]['points'])
        assert all(gid.startswith('forest-point-' + key + '-') for gid in points)
        reference = svg.find('.//s:g[@id="forest-reference"]/s:path', SVG)
        reference_x = float(reference.attrib['d'].split()[1])
        assert reference_x * 4 / 3 == pytest.approx(web['x_to_css'][1], abs=1e-5)
        for point in rows[key]['points']:
            x, y = points[f'forest-point-{key}-{point["id"]}']
            expected_x = web['x_to_css'][0] * point['x'] + web['x_to_css'][1]
            assert x * 4 / 3 == pytest.approx(expected_x, abs=1e-5)
            assert 0 < y * 4 / 3 < 32
            if point['x'] == 0:
                assert x == pytest.approx(reference_x)
        if key in ('thin', 'singleton'):
            assert svg.find('.//s:g[@id="forest-primary-box-' + key + '"]', SVG) is None
            assert all(value is None for value in rows[key]['coordinates'].values())
    assert rows['flagged']['points'][-1]['class'] == 'outlier'
    assert rows['thin']['points'][0]['style']['fill'] is False
    assert rows['singleton']['points'][0]['style']['marker'] == 'x'

    original_points = {key: point_positions(root(output, filename)) for key, filename in web['rows'].items()}
    row_csv = Path(cfg['DataSet'][0]['path']).read_text().splitlines()
    reversed_csv = tmp_path / 'reversed.csv'
    reversed_csv.write_text('\n'.join([row_csv[0], *reversed(row_csv[1:])]) + '\n')
    cfg['DataSet'][0]['path'] = str(reversed_csv)
    cfg['output']['dir'] = 'reordered'
    file.write_text(yaml.safe_dump(cfg))
    command(tmp_path, file.name)
    reordered = json.loads((tmp_path / 'reordered/web-distributions.layout.json').read_text())
    assert reordered['shared_domain'] == layout['shared_domain']
    assert reordered['web_rows'] == web
    for key, filename in web['rows'].items():
        assert point_positions(root(tmp_path / 'reordered', filename)) == original_points[key]


@pytest.mark.parametrize('settings', [{'width_px': 640, 'row_height_px': 40}, {}])
def test_web_rows_custom_size_and_frozen_scale(tmp_path, settings):
    from jarvisplot.forest_contract import load_forest_tables, solve_forest

    cfg = config()
    info = cfg['Figures'][0]
    info['web_rows'] = settings
    info['x']['label'] = 'Weight (kg)'
    info.setdefault('forest', {})['axis'] = {'tick_suffix': ' kg'}
    frames = load_forest_tables(cfg, base_dir=str(tmp_path))
    full = solve_forest(info, frames)
    fixed = deepcopy(info)
    fixed['x'].update(lim=full['shared_domain'], ticks=full['shared_ticks'])
    for keys in (['eligible', 'thin'], ['singleton']):
        selected = {name: table[table['row'].isin(keys)] for name, table in frames.items()}
        page = solve_forest(fixed, selected)
        assert page['shared_domain'] == full['shared_domain']
        assert page['shared_ticks'] == full['shared_ticks']
        assert page['geometry']['plot_left_mm'] == full['geometry']['plot_left_mm']
        assert page['geometry']['plot_right_mm'] == full['geometry']['plot_right_mm']
    path = tmp_path / 'plots.yaml'
    path.write_text(yaml.safe_dump(cfg))
    command(tmp_path, path.name)
    layout = json.loads((tmp_path / 'figures/web-distributions.layout.json').read_text())
    web = layout['web_rows']
    assert web['width_px'] == settings.get('width_px', 560)
    assert web['row_height_px'] == settings.get('row_height_px', 32)
    header = root(tmp_path / 'figures', web['header'])
    assert 'Weight (kg)' in ''.join(header.itertext())
    assert all(text.text.endswith(' kg') for text in header.findall('.//s:text', SVG)[1:])


@pytest.mark.parametrize('settings', [{'width_px': 0}, {'row_height_px': 8}, {'width_px': True},
                                      {'row_height_px': float('inf')}, {'unknown': 4}])
def test_invalid_web_cell_sizes_are_rejected(settings):
    from jarvisplot.validation import validate_config

    cfg = config()
    cfg['Figures'][0]['web_rows'] = settings
    assert not validate_config(cfg).ok
