"""Report-grid sizing and native histogram membership/geometry through the CLI."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'Example/web/report'
SVG = {'s': 'http://www.w3.org/2000/svg'}


def cli(directory, *args, ok=True):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND='Agg',
               JARVIS_HOME=str(directory / 'registry'))
    result = subprocess.run([sys.executable, '-c',
                             'from jarvisplot.client import main; raise SystemExit(main())', *args],
                            cwd=directory, env=env, text=True, capture_output=True)
    assert (result.returncode == 0) == ok, result.stdout + result.stderr
    return result.stdout


def render(directory, cfg):
    file = directory / 'plots.yaml'
    file.write_text(yaml.safe_dump(cfg))
    assert json.loads(cli(directory, 'doctor', file.name, '--json'))['ok']
    cli(directory, file.name)
    return directory / cfg['output']['dir']


def fixture(name):
    cfg = yaml.safe_load((EXAMPLES / name).read_text())
    for source in cfg['DataSet']:
        source['path'] = str((EXAMPLES / source['path']).resolve())
    cfg['output']['dir'] = 'figures'
    return cfg


def payload(output, name):
    return json.loads((output / f'{name}.interaction.json').read_text())


@pytest.mark.parametrize('dpi', [96, 160, 192])
def test_report_spans_and_raster_css_mapping(tmp_path, dpi):
    cfg = fixture('input-features.yaml')
    original = cfg['Figures'][0]
    spans = [('web4x1', 272), ('web3x1', 368), ('web2x1', 560), ('web1x1', 1136)]
    cfg['Figures'] = []
    for family, width in spans:
        figure = deepcopy(original)
        figure.update(name=family, style=[family, 'rect'])
        cfg['Figures'].append(figure)
    cfg['output'].update(dpi=dpi, formats=['svg', 'png', 'pdf', 'jpeg'])
    output = render(tmp_path, cfg)
    for family, width in spans:
        doc = ET.parse(output / f'{family}.svg').getroot()
        data = payload(output, family)
        assert list(map(float, doc.get('viewBox').split())) == pytest.approx(data['view_box'])
        assert float(doc.get('width').removesuffix('pt')) * 96 / 72 == pytest.approx(width)
        height = data['view_box'][3] * 96 / 72
        assert height % 8 == pytest.approx(0)
        for suffix in ('png', 'jpeg'):
            with Image.open(output / f'{family}.{suffix}') as image:
                assert image.size == (int(width * dpi / 96), int(height * dpi / 96))
        media_box = re.search(rb'/MediaBox\s*\[([^]]+)\]', (output / f'{family}.pdf').read_bytes())[1]
        assert list(map(float, media_box.split())) == pytest.approx(data['view_box'])
        for mark in data['marks']:
            transform = np.asarray(data['axes'][mark['axes']]['data_to_svg'])
            left = transform @ [mark['bin']['left'], 0, 1]
            right = transform @ [mark['bin']['right'], mark['bin']['height'], 1]
            values = np.array(list(map(float, re.findall(r'-?\d+(?:\.\d+)?', mark['hit_region']['d'])))).reshape(-1, 2)
            assert values.min(axis=0) == pytest.approx([left[0], right[1]], abs=1e-5)
            assert values.max(axis=0) == pytest.approx([right[0], left[1]], abs=1e-5)


@pytest.mark.parametrize('native_categories', [False, True])
def test_ten_categories_in_three_columns(tmp_path, native_categories):
    names = ['Forequarter', 'Loin (3 rib)', 'Striploin', 'Tenderloin', 'Brisket',
             'Chuck', 'Blade', 'Silverside', 'Knuckle', 'Shank']
    cfg = fixture('input-features.yaml')
    figure = cfg['Figures'][0]
    figure['frame']['ax'].update(title=None, xlim=[-.5, 9.5], labels={'x': 'Products', 'y': 'Pieces'},
                                ticks={'x': {'positions': list(range(10)), 'labels': names}})
    figure['layers'] = [{'name': 'categories', 'axes': 'ax', 'method': 'bar',
                         'coordinates': {'x': list(range(10)), 'height': list(range(1, 11))}}]
    if native_categories:
        figure['frame']['ax'].pop('ticks')
        figure['layers'][0]['coordinates']['x'] = names
    output = render(tmp_path, cfg)
    svg = (output / 'input-features-3c.svg').read_text()
    assert all(name in svg for name in names)
    # Matplotlib writes one rotated text group per label; no locator drops a category.
    assert svg.count('rotate(-90)') >= 10
    sidecar = payload(output, 'input-features-3c')
    assert len(sidecar['marks']) == 10
    assert sidecar['view_box'][2] == 204
    bounds = sidecar['axes']['ax']['bounds']
    assert bounds[1] + bounds[3] < sidecar['view_box'][3] - 50


def histogram_config(directory, values, edges):
    source = directory / 'values.csv'
    source.write_text('value,keep\n' + ''.join(f'{v},1\n' for v in values))
    cfg = fixture('input-features.yaml')
    cfg['DataSet'] = [{'name': 'values', 'type': 'csv', 'path': str(source)}]
    figure = cfg['Figures'][0]
    figure.update(name='hist', style=['web2x1', 'rect'])
    figure['frame']['ax'].update(xlim=[edges[0], edges[-1]], ylim=[0, 10], title=None)
    figure['layers'][0].update(data=[{'source': 'values'}], coordinates={'x': {'expr': 'value'}},
                               style={'bins': edges, 'color': '#537f6b'})
    figure['layers'].append({'name': 'threshold', 'axes': 'ax', 'method': 'plot',
                             'coordinates': {'x': [2, 2], 'y': [0, 10]},
                             'style': {'color': '#a56b42', 'linestyle': '--'}})
    cfg['output'].update(formats=['svg', 'png'])
    return cfg


@pytest.mark.parametrize('values', [[], [-1, 0, 1, 2, 2, 4, 10, 20]])
def test_native_hist_counts_boundaries_empty_and_zoom(tmp_path, values):
    edges = [0, 1, 3, 5, 10]
    cfg = histogram_config(tmp_path, values, edges)
    output = render(tmp_path, cfg)
    data = payload(output, 'hist')
    hist = data['histograms'][0]
    figure, ax = plt.subplots()
    static, native_edges, _ = ax.hist(values, bins=edges)
    plt.close(figure)
    assert [b['height'] for b in hist['bins']] == static.tolist()
    assert [b['count'] for b in hist['bins']] == static.tolist()
    assert [b['left'] for b in hist['bins']] == native_edges[:-1].tolist()
    assert all(b['left_closed'] for b in hist['bins'])
    assert [b['right_closed'] for b in hist['bins']] == [False, False, False, True]
    assert hist['sample_count'] == len(values)
    assert hist['underflow_count'] == hist['overflow_count'] == (1 if values else 0)
    assert len(data['marks']) == sum(static > 0)
    assert 'kg' in (output / 'hist.svg').read_text()
    assert len(ET.parse(output / 'hist.svg').findall('.//s:g[@id="jarvis-hit-regions"]/s:path', SVG)) == sum(static > 0)
    if values:
        assert hist['bins'][-1]['count'] == 1  # The last RIGHT boundary is included.
    else:
        assert data['axes']['ax']['xlim'] == [0, 10]
        assert data['histograms'][0]['included_count'] == 0
        assert '#a56b42' in (output / 'hist.svg').read_text()  # Threshold survives.
    original_ids = [b['id'] for b in hist['bins']]
    cfg['output']['dir'] = 'zoom'
    cfg['Figures'][0]['frame']['ax']['xlim'] = [1, 4]
    render(tmp_path, cfg)
    zoom = payload(tmp_path / 'zoom', 'hist')
    assert [b['id'] for b in zoom['histograms'][0]['bins']] == original_ids
    assert [b['count'] for b in zoom['histograms'][0]['bins']] == static.tolist()
    assert all(m['hit_region']['clip_bounds'] == zoom['axes']['ax']['bounds'] for m in zoom['marks'])


def test_hist_filter_expression_log_transform_and_stable_ids(tmp_path):
    cfg = histogram_config(tmp_path, [.5, 1, 2, 4, 10, 20], [1, 2, 5, 10, 20, 50])
    layer = cfg['Figures'][0]['layers'][0]
    layer['coordinates']['x']['expr'] = 'value * 2'
    layer['data'][0]['transform'] = [{'filter': 'value >= 1'}]
    cfg['Figures'][0]['frame']['ax']['xscale'] = 'log'
    output = render(tmp_path, cfg)
    data = payload(output, 'hist')
    hist = data['histograms'][0]
    assert [b['count'] for b in hist['bins']] == [0, 2, 1, 0, 2]
    assert hist['sample_count'] == 5
    assert data['axes']['ax']['xscale'] == 'log'
    for mark in data['marks']:
        assert mark['kind'] == 'hist'
        assert mark['values']['count'] == mark['bin']['count']
        assert mark['units']['x'] == 'kg'
        assert f"count {mark['bin']['count']}" in (output / 'hist.svg').read_text()
        axis = data['axes']['ax']
        box = axis['bounds']
        edges = (mark['bin']['left'], mark['bin']['right'])
        expected = box[0] + box[2] * np.log(np.array(edges) / axis['xlim'][0]) / np.log(axis['xlim'][1] / axis['xlim'][0])
        path = np.array(list(map(float, re.findall(r'-?\d+(?:\.\d+)?', mark['hit_region']['d'])))).reshape(-1, 2)
        assert [path[:, 0].min(), path[:, 0].max()] == pytest.approx(expected, abs=1e-5)
    cfg['output']['dir'] = 'filtered'
    layer['data'][0]['transform'] = [{'filter': 'value >= 10'}]
    render(tmp_path, cfg)
    filtered = payload(tmp_path / 'filtered', 'hist')['histograms'][0]
    assert [b['id'] for b in filtered['bins']] == [b['id'] for b in hist['bins']]
    assert [b['count'] for b in filtered['bins']] == [0, 0, 0, 0, 2]
    layer['data'][0]['transform'] = [{'filter': 'value > 100'}]
    cfg['output']['dir'] = 'empty-filter'
    render(tmp_path, cfg)
    empty = payload(tmp_path / 'empty-filter', 'hist')
    assert not empty['marks'] and not empty['histograms'][0]['included_count']


def test_report_examples_and_capabilities(tmp_path):
    for name in ('input-features.yaml', 'product-dispersion.yaml', 'forest-table.yaml'):
        render(tmp_path, fixture(name))
    styles = json.loads(cli(tmp_path, 'cap', 'styles', '--json'))['data']['styles']
    for style in styles:
        if style['style'][0].startswith('web'):
            assert style['web_grids']['beefcot_report']['baseline_px'] == 8
            if style['token'] == 'rect':
                assert 'hist' in style['interaction_methods']
    cfg = fixture('input-features.yaml')
    cfg['Figures'][0]['style'] = ['a4paper', 'rect']
    file = tmp_path / 'invalid.yaml'
    file.write_text(yaml.safe_dump(cfg))
    report = json.loads(cli(tmp_path, 'doctor', file.name, '--json', ok=False))
    assert not report['ok']


@pytest.mark.parametrize('histtype,orientation', [('bar', 'vertical'), ('barstacked', 'vertical'),
                                               ('bar', 'horizontal')])
def test_native_hist_multiple_series_and_repeated_empty_edges(histtype, orientation):
    from jarvisplot.Figure.web_interaction import _histogram_records

    samples = [[0, 1, 2], [1, 1, 2, 2]]
    edges = [0, 1, 1, 1, 2]
    figure, ax = plt.subplots()
    style = dict(x=samples, bins=edges, histtype=histtype, orientation=orientation)
    native = ax.hist(**style)
    records = _histogram_records(ax, 'ax', 'input', style, native, {}, {'a': None, 'b': None})
    assert [record.series for record in records] == ['input:a', 'input:b']
    all_ids = []
    for index, record in enumerate(records):
        bins = record.histogram['bins']
        assert [b['count'] for b in bins] == np.histogram(samples[index], bins=edges)[0].tolist()
        assert [b['height'] for b in bins] == native[0][index].tolist()
        all_ids.extend(b['id'] for b in bins)
        if orientation == 'horizontal':
            assert record.channels['x'] == [p.get_width() for p in native[2][index].patches]
    assert len(all_ids) == len(set(all_ids))
    plt.close(figure)
