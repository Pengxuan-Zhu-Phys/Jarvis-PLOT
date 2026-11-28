"""Web canvases and interaction geometry through the public render entry point."""

import json
import os
from copy import deepcopy
from pathlib import Path
import re
import shutil
import subprocess
import sys
from xml.etree import ElementTree

from PIL import Image
import pytest
import yaml

from jarvisplot.dryrun_runtime import dryrun_config


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'Example' / 'web'
WEB_SIZES = {'web1x1': (1395, 480), 'web2x1': (687, 360), 'web3x1': (452, 300),
             'web4x1': (334, 260), 'web6x1': (216, 220)}


def test_web_cli_exports_and_stable_hit_regions(tmp_path):
    for name in ('plot.yaml', 'shares.csv'):
        shutil.copy(EXAMPLE / name, tmp_path)
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND='Agg', JARVIS_HOME=str(tmp_path / 'registry'))

    def cli(*args):
        result = subprocess.run(
            [sys.executable, '-c', 'from jarvisplot.client import main; raise SystemExit(main())', *args],
            cwd=tmp_path, env=env, text=True, capture_output=True, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    assert json.loads(cli('doctor', 'plot.yaml', '--json'))['ok'] is True
    cli('plot.yaml')
    figures = tmp_path / 'figures'
    for name, size in WEB_SIZES.items():
        svg = ElementTree.parse(figures / f'{name}.svg').getroot()
        metadata = json.loads((figures / f'{name}.interaction.json').read_text())
        assert metadata['schema_version'] == 1
        assert [float(value) for value in svg.attrib['viewBox'].split()] == pytest.approx(metadata['view_box'])
        assert metadata['view_box'][2:] == pytest.approx([length * 0.75 for length in size])
        _, _, width, height = metadata['axes']['ax']['bounds']
        assert width == pytest.approx(2 * height)
        assert [mark['row_id'] for mark in metadata['marks']] == ['001', '002', '003']
        assert {mark['series'] for mark in metadata['marks']} == {'product_share'}
        visible = [path.attrib['d'] for path in svg.iter('{http://www.w3.org/2000/svg}path')
                   if ' C ' in path.get('d', '')
                   and any(f'fill: {color}' in path.get('style', '')
                           for color in ('#1f4d3a', '#56806b', '#a56b42'))]
        assert len(visible) == 3
        for path, mark in zip(visible, metadata['marks']):
            hit = mark['hit_region']['d']
            assert re.findall('[MLQCZ]', hit) == re.findall('[MLQCZ]', path.upper())
            assert [float(value) for value in hit.split() if value not in 'MLQCZ'] == pytest.approx(
                [float(value) for value in path.upper().split() if value not in 'MLQCZ'], abs=1e-5)
        for extension in ('png', 'jpeg'):
            with Image.open(figures / f'{name}.{extension}') as image:
                assert image.size == size
        pdf = (figures / f'{name}.pdf').read_bytes()
        media_box = re.search(rb'/MediaBox\s*\[([^]]+)\]', pdf)[1]
        assert [float(value) for value in media_box.split()] == pytest.approx(metadata['view_box'])

    for name, size in WEB_SIZES.items():
        full = json.loads((figures / f'{name}_full.interaction.json').read_text())
        _, _, full_width, full_height = full['axes']['ax']['bounds']
        assert full_width == pytest.approx(full_height)
        assert full['view_box'][2:] == pytest.approx([length * 0.75 for length in size])
        with Image.open(figures / f'{name}_full.png') as image:
            assert image.size == size

    before = (figures / 'web2x1.interaction.json').read_bytes()
    cfg = yaml.safe_load((tmp_path / 'plot.yaml').read_text())
    legacy = deepcopy(cfg['Figures'][1])
    legacy['style'] = ['web', '2x1']
    legacy['layers'][0]['style'] = {'start_angle': 180, 'sweep': 180}
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(dict(cfg, Figures=[legacy])))
    cli('plot.yaml')
    assert (figures / 'web2x1.interaction.json').read_bytes() == before

    cfg['Figures'] = [cfg['Figures'][2]]
    cfg['Figures'][0]['layers'][0]['style'] = {'labels': 'inside'}
    cfg['output']['formats'] = ['svg']
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(cfg))
    (tmp_path / 'shares.csv').write_text('id,label,weight,color\n001,Whole,100,gray\n')
    cli('plot.yaml')
    sidecar = json.loads((figures / 'web3x1.interaction.json').read_text())
    assert [mark['row_id'] for mark in sidecar['marks']] == ['001']
    assert sidecar['axes']['ax']['bounds'][2] == pytest.approx(2 * sidecar['axes']['ax']['bounds'][3])

    long_label = 'Long' * 40
    (tmp_path / 'shares.csv').write_text(f'id,label,weight,color\n001,Wide,10000,gray\n002,{long_label},1,gray\n')
    cli('plot.yaml')
    svg = (figures / 'web3x1.svg').read_text()
    assert ''.join(re.findall(r'<!-- ([Long]+) -->', svg)) == long_label
    assert long_label not in svg  # Long labels wrap at the canvas edge.
    geometry = (figures / 'web3x1.interaction.json').read_bytes()

    cfg['Figures'][0]['layers'][0]['style']['label_overflow'] = 'hide'
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(cfg))
    cli('plot.yaml')
    svg = (figures / 'web3x1.svg').read_text()
    assert 'Wide' in svg and 'LongLong' not in svg
    assert (figures / 'web3x1.interaction.json').read_bytes() == geometry
    sidecar = json.loads((figures / 'web3x1.interaction.json').read_text())
    assert [mark['row_id'] for mark in sidecar['marks']] == ['001', '002']

    cfg['Figures'][0]['layers'][0]['style']['label_box'] = False
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(cfg))
    (tmp_path / 'shares.csv').write_text('id,label,weight,color\n001,Light,1,#90ed7d\n002,Dark,1,#434348\n')
    assert json.loads(cli('doctor', 'plot.yaml', '--json'))['ok'] is True
    cli('plot.yaml')
    svg = (figures / 'web3x1.svg').read_text()
    labels = [group for group in re.split(r'<g id="text_\d+">', svg)
              if '<!-- Light -->' in group or '<!-- Dark -->' in group]
    assert len(labels) == 2
    assert all('id="patch_' not in label for label in labels)
    assert '<!-- Light -->' in labels[0]
    assert '<!-- Dark -->' in labels[1] and 'fill: #ffffff' in labels[1]

    cfg['Figures'][0]['layers'][0]['style']['label_overflow'] = 'show'
    (tmp_path / 'plot.yaml').write_text(yaml.safe_dump(cfg))
    (tmp_path / 'shares.csv').write_text(
        'id,label,weight,color\n001,"Chuck 4 Rib\n(Inc, Blade/Neck/PE Brisket)",1,gray\n'
        '002,Butt,1,gray\n'
    )
    assert json.loads(cli('doctor', 'plot.yaml', '--json'))['ok'] is True
    cli('plot.yaml')
    labels = re.findall(r'<!-- (.*?) -->', (figures / 'web3x1.svg').read_text())
    assert labels[-5:] == ['Chuck 4 Rib', '(Inc, Blade/Neck/PE Brisket)', '50.0%', 'Butt', '50.0%']


def test_web_slices_inset_the_whole_border_and_round_the_corners():
    from math import cos, pi, radians, sin

    from jarvisplot.Figure.pie_runtime import sector_path

    quarter = sector_path(0, radians(90), 1, 0, 0.08)
    assert quarter.contains_point((cos(radians(45)) * 0.95, sin(radians(45)) * 0.95))
    assert not quarter.contains_point((1, 0))
    assert not quarter.contains_point((0, 1))

    inset = 0.02
    band = sector_path(0, pi / 2, 1, 0.5, 0.04, inset)
    mid = cos(pi / 4)
    assert band.contains_point((0.75 * mid, 0.75 * mid))
    assert not band.contains_point((0.995 * mid, 0.995 * mid))
    assert not band.contains_point((0.505 * mid, 0.505 * mid))
    assert not band.contains_point((0.8, 0.0))
    assert not band.contains_point((0.8, 0.01))
    assert band.contains_point((0.8, 0.05))
    # The sharp inset corner is cut off by the fillet.
    assert not band.contains_point((0.97, 0.03))

    left = sector_path(0, pi / 2, 1, 0.5, 0.03, inset)
    right = sector_path(pi / 2, pi, 1, 0.5, 0.03, inset)
    for height in (0.60, 0.75, 0.92):
        assert not left.contains_point((0.0, height))
        assert not right.contains_point((0.0, height))
        assert not left.contains_point((0.01, height))
        assert left.contains_point((0.05, height))
        assert right.contains_point((-0.05, height))

    turned = sector_path(2.0, 2.0 + pi / 2, 1, 0.5, 0.03, inset)
    assert turned.contains_point((0.75 * cos(2.0 + pi / 4), 0.75 * sin(2.0 + pi / 4)))
    wide = sector_path(0, radians(216), 1, 0, 0.04, inset)
    assert wide.contains_point((cos(radians(108)) * 0.6, sin(radians(108)) * 0.6))
    assert not wide.contains_point((0.5, 0.0))
    assert not wide.contains_point((0.0, 0.0))
    narrow = sector_path(0, radians(36), 1, 0.55, 0.04, inset)
    assert narrow.contains_point((0.78 * cos(radians(18)), 0.78 * sin(radians(18))))
    assert sector_path(0, 0.01, 1, 0.55, 0.05, 0.05) is None


def test_duplicate_id_is_rejected_even_on_a_zero_row(tmp_path):
    cfg = yaml.safe_load((EXAMPLE / 'plot.yaml').read_text())
    cfg['Figures'] = cfg['Figures'][:1]
    (tmp_path / 'shares.csv').write_text('id,label,weight,color\n001,First,1,gray\n001,Zero,0,gray\n')
    report, bag = dryrun_config(cfg, base_dir=str(tmp_path))
    assert report['ok'] is False
    assert any("column 'id', CSV record 2: duplicate row ID '001'" in item.message for item in bag)
