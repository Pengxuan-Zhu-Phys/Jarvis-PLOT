"""Render and compare real Dataset Reports without changing their source files.

python tools/verify_web_report_cards.py --reports /path/to/dataset-reports --output Workshop/report-cards
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from html import escape
import json
import os
from pathlib import Path
import sys
from shutil import copyfile
from xml.etree import ElementTree as ET
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jarvisplot.core import JarvisPLOT
from jarvisplot.Figure.figure import Figure


def plain(value):
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.number)):
        return float(value) if np.isfinite(value) else None
    return value


def render(config, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    config['project'] = {'workdir': str(file.parent / 'work')}
    config['output'] = {'dir': str(file.parent), 'formats': ['svg', 'png'], 'dpi': 192, 'interaction': True}
    file.write_text(yaml.safe_dump(config, sort_keys=False))
    result = {}
    save = Figure.savefig
    def capture(fig):
        save(fig)
        ax = fig.ax.ax
        result[fig.name] = {
            'size_px': np.round(fig.fig.get_size_inches() * 96, 6).tolist(),
            'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()),
            'xlabel': ax.get_xlabel(), 'ylabel': ax.get_ylabel(),
            'annotations': [text.get_text() for text in ax.texts],
            'hist_bar_colors': [plain(patch.get_facecolor()) for patch in ax.patches],
            'legend': [text.get_text() for text in ax.get_legend().get_texts()] if ax.get_legend() else [],
            'ylabels': [label.get_text() for label in ax.get_yticklabels()],
            'marks': [{'series': mark.series, 'method': mark.kind,
                       'channels': plain(mark.channels), 'histogram': plain(mark.histogram)}
                      for mark in fig._web_marks],
            'scatter': [{'xy': plain(np.ma.filled(artist.get_offsets(), np.nan)),
                         'face': plain(artist.get_facecolors()), 'edge': plain(artist.get_edgecolors()),
                         'path': plain(artist.get_paths()[0].vertices)} for artist in ax.collections],
            'lines': [{'xy': plain(line.get_xydata()), 'color': line.get_color(),
                       'linestyle': line.get_linestyle()} for line in ax.lines],
        }
        with Image.open(file.parent / f'{fig.name}.png') as png:
            assert png.size == tuple(round(v * 2) for v in result[fig.name]['size_px'])
        if getattr(fig, '_web_preset', None):
            canvas = FigureCanvasAgg(fig.fig)
            canvas.draw()
            texts = [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]
            if fig._web_title is not None:
                texts.append(fig._web_title)
            if ax.get_legend() is not None:
                texts.append(ax.get_legend())
            for text in texts:
                if not text.get_visible():
                    continue
                box = text.get_window_extent(canvas.get_renderer())
                assert box.xmin >= -.5 and box.ymin >= -.5, (fig.name, 'text outside canvas', box)
                assert box.xmax <= fig.fig.bbox.width + .5 and box.ymax <= fig.fig.bbox.height + .5, (fig.name, box)
    with patch.object(Figure, 'savefig', capture):
        try:
            JarvisPLOT(argv=[str(file)]).init()
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    assert len(result) == len(config['Figures'])
    return result


def check_source_cover(report, figure, compact, output, design, scale):
    """Compare saved SVG, CSV membership and exported bin metadata independently."""
    name = figure['name']
    key = name.removeprefix('target_')
    layer, = figure['layers']
    edges = np.asarray(layer['style']['bins'])
    animals = pd.read_csv(report / 'animals.csv')
    recorded = animals[key].dropna()
    placed_kg = animals.loc[animals.placed == 1, key].dropna() * scale
    counts, _ = np.histogram(placed_kg, edges)

    saved = report / 'figures/cards' / f'{name}.svg'
    root = ET.parse(saved).getroot()
    reference_bins = root.findall('.//{*}rect[@data-count]')
    assert len(reference_bins) == len(counts), (name, 'reference bin count')
    payload = json.loads((output / 'compact' / f'{name}.interaction.json').read_text())
    rendered = payload['histograms'][0]['bins']
    assert len(rendered) == len(counts)
    plot = design['plot']
    expected_bounds = [plot['left'], plot['top'], plot['right'] - plot['left'], plot['bottom'] - plot['top']]
    np.testing.assert_allclose(payload['axes']['ax']['bounds'], expected_bounds, atol=1e-7)
    assert compact['size_px'] == [design['width'], design['height']]
    assert compact['ylim'][0] == 0
    for i, (bar, new_bin, expected) in enumerate(zip(reference_bins, rendered, counts)):
        assert new_bin['left'] == edges[i] and new_bin['right'] == edges[i + 1]
        assert new_bin['left_closed'] and new_bin['right_closed'] == (i == len(counts) - 1)
        assert int(bar.attrib['data-count']) == new_bin['count'] == expected, (name, i, 'count')
        # The saved SVG rounds its CSS coordinates. Check the span as well as
        # the count so moving a bin with the same count is still detected.
        fraction = (edges[i:i + 2] - edges[0]) / (edges[-1] - edges[0])
        x0, x1 = plot['left'] + fraction * expected_bounds[2]
        np.testing.assert_allclose([float(bar.attrib['x']), float(bar.attrib['width'])],
                                   [x0, x1 - x0], rtol=0, atol=.001)
    reference_dir = output / 'reference'
    reference_dir.mkdir(exist_ok=True)
    copyfile(saved, reference_dir / saved.name)
    return {'recorded': len(recorded), 'included': int(sum(counts)), 'counts': counts.tolist(),
            'saved_svg': f'reference/{saved.name}', 'csv_and_saved_svg_match': True}


def check_diagnostic_sources(figure, actual, tables):
    """Check native artists against the supplied observation order and group."""
    name = figure['name']
    scatters, lines = iter(actual['scatter']), iter(actual['lines'])
    current = tables['iforest_thresholds'].loc[lambda t: t.current]
    threshold = current.threshold.item()
    for layer in figure['layers']:
        kind, series = layer['method'], layer['name']
        source = layer['data'][0]
        if 'generate' in source:
            coords = source['generate']['columns']
            line = next(lines)
            xy = np.column_stack([coords[d]['values'] for d in ('x', 'y')])
            np.testing.assert_allclose(line['xy'], xy)
            assert any(np.all(xy[:, d] == threshold) for d in (0, 1))
            assert (line['color'], line['linestyle']) == (layer['style']['color'], layer['style']['linestyle'])
            continue
        rows = tables[source['source']]
        if kind == 'hist':
            expected, _ = np.histogram(rows.iforest_score.dropna(), layer['style']['bins'])
            bins = actual['marks'][0]['histogram']['bins']
            np.testing.assert_array_equal([b['count'] for b in bins], expected)
            continue
        if series == 'current':
            rows = current
        elif kind == 'scatter':
            rows = rows.loc[rows.iforest_label == series]
        columns = [layer['coordinates'][d]['expr'] for d in ('x', 'y')]
        xy = rows[columns].dropna().to_numpy()
        artist = next(scatters if kind == 'scatter' else lines)
        np.testing.assert_allclose(artist['xy'], xy, err_msg=f'{name}/{series}')
        style = layer['style']
        if kind == 'scatter':
            marker = MarkerStyle(style['marker'])
            np.testing.assert_allclose(artist['path'], marker.get_path().transformed(marker.get_transform()).vertices)
            if style.get('facecolor') == 'none':
                assert not artist['face']
                np.testing.assert_allclose(artist['edge'][0], to_rgba(style['edgecolor']))
            else:
                np.testing.assert_allclose(artist['face'][0], to_rgba(style['color']))
    if name == 'iforest_top':
        ids = tables['iforest_top'].sort_values('top_position').id.astype(str)
        assert actual['ylabels'] == ids.tolist()
    assert actual['xlabel'] == figure['frame']['ax']['labels']['x']
    assert actual['ylabel'] == figure['frame']['ax']['labels']['y']


def check_dispersion(report, figure, actual, target_percent):
    cells = pd.read_csv(report / 'cells.csv')
    eligible = cells.loc[(cells.target == 'y5') & ~cells.thin, 'cv_pct'].dropna()
    histograms = [m['histogram'] for m in actual['marks'] if m['method'] == 'hist']
    if eligible.empty:
        assert not histograms and 'No eligible bins' in actual['annotations']
        assert actual['ylabels'] == ['0', '1']
    else:
        hist_layer = next(layer for layer in figure['layers'] if layer['method'] == 'hist')
        counts, _ = np.histogram(eligible, bins=hist_layer['style']['bins'])
        np.testing.assert_array_equal([b['count'] for b in histograms[0]['bins']], counts)
        assert all(color == list(to_rgba(hist_layer['style']['color'])) for color in actual['hist_bar_colors'])
    threshold, = actual['lines']
    assert all(x == target_percent for x, _ in threshold['xy'])
    assert threshold['color'] == '#985817' and threshold['linestyle'] == '--'
    return {'eligible_groups': len(eligible), 'threshold_percent': target_percent,
            'y_tick_labels': actual['ylabels']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('JARVIS_HOME', str(output / 'registry'))
    results, cards = {}, []
    for name, target in [('murdoch_core3_bins_05', 'target_y1'), ('murdoch_rf_12_features', 'target_y16')]:
        source = args.reports.resolve() / name
        diagnostics = yaml.safe_load((source / 'figures/isolation_forest.yaml').read_text())
        plots = yaml.safe_load((source / 'figures/plots.yaml').read_text())
        original = {'DataSet': diagnostics['DataSet'] + plots['DataSet'],
                    'Figures': diagnostics['Figures'] + [f for f in plots['Figures'] if f['name'] in (target, 'bin_error_y5')]}
        for dataset in original['DataSet']:
            dataset['path'] = str((source / 'figures' / dataset['path']).resolve())
        compact = deepcopy(original)
        for fig in compact['Figures']:
            fig.update(style=['web3x1', 'rect'], web_grid='beefcot_report',
                       web_preset='hist_cover' if fig['name'] == target else 'diagnostic')
            if fig['name'] == 'bin_error_y5':
                ticks = fig['frame']['ax'].setdefault('ticks', {})
                ticks['y'] = {'semantic': 'count'}  # Remove the RF temporary explicit ticks.
        tables = {spec['name']: pd.read_csv(spec['path'], dtype={'id': str}) for spec in diagnostics['DataSet']}
        resolved = yaml.safe_load((source / 'resolved_check.yaml').read_text())
        design = json.loads((source.parents[2] / 'designs/web-card-plot.json').read_text())
        before = render(original, output / name / 'original/plots.yaml')
        after = render(compact, output / name / 'compact/plots.yaml')
        checks = {}
        for fig in original['Figures']:
            key = fig['name']
            first, second = before[key], after[key]
            for field in ('xlim', 'ylim', 'xlabel', 'ylabel', 'legend', 'marks', 'scatter', 'lines'):
                # A cover starts its count axis at zero; its native counts still
                # match the full histogram exactly. These reports already do so.
                assert first[field] == second[field], (name, key, field)
            if key == 'iforest_top':
                assert first['ylabels'] == second['ylabels']
                assert second['size_px'][1] % 8 == 0
            elif key == target:
                assert second['size_px'] == [368, 200]
            else:
                assert second['size_px'] == [368, 232]
            histograms = [mark['histogram'] for mark in second['marks'] if mark['method'] == 'hist']
            for histogram in histograms:
                assert all(bin['height'] == bin['count'] for bin in histogram['bins'])
            checks[key] = {'size_px': second['size_px'], 'layers': len(fig['layers']),
                           'histograms': histograms, 'native_data_and_styles_match': True,
                           'labels': {'x': second['xlabel'], 'y': second['ylabel'], 'legend': second['legend']},
                           'series': [{'name': mark['series'], 'method': mark['method'],
                                       'observations': len(mark['channels'].get('x', []))}
                                      for mark in second['marks']],
                           'reference_lines': [line for line in second['lines'] if line['linestyle'] == '--']}
            reference_link = ''
            if key == target:
                checks[key]['source_cover'] = check_source_cover(
                    source, fig, second, output / name, design, resolved['output']['target_histogram']['scale'])
                reference_link = f' · <a href="{name}/reference/{key}.svg">BeefCOT cover SVG</a>'
            elif key.startswith('iforest_'):
                check_diagnostic_sources(fig, second, tables)
                checks[key]['source_coordinates_match'] = True
            elif key == 'bin_error_y5':
                checks[key]['source_dispersion'] = check_dispersion(source, fig, second, resolved['cells']['cv_target'] * 100)
            stem = f'{name}/compact/{key}'
            old = f'{name}/original/{key}'
            cards.append(f'<article><h3>{escape(name)} / {escape(key)}</h3>'
                         f'<img src="{stem}.svg" data-stem="{stem}" width="368" alt="{escape(key)}">'
                         f'<p><a href="{stem}.svg">SVG</a> · <a href="{stem}.png">2× PNG</a> · '
                         f'<a href="{old}.svg">Original SVG</a> · <a href="{old}.png">Original PNG</a>{reference_link}</p></article>')
        results[name] = {'diagnostic_count': len(diagnostics['Figures']), 'figures': checks}
    from jarvisplot.version import get_version
    import matplotlib

    (output / 'verification.json').write_text(json.dumps({'version': get_version(),
        'matplotlib': matplotlib.__version__, 'published': False, 'reports': results}, indent=2))
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Dataset Report cards</title>'
        '<style>body{background:#edf1eb;color:#34483e;font:13px Helvetica,Arial,sans-serif;margin:32px}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,400px);gap:24px}'
        'article{background:#fbfaf7;padding:16px;border-radius:12px}h3{font-size:13px}img{display:block}'
        'a{color:#35634f}</style><h1>Dataset Report — native JarvisPLOT cards</h1>'
        '<p><button onclick="document.querySelectorAll(\'img\').forEach(i=>i.src=i.dataset.stem+\'.svg\')">SVG</button> '
        '<button onclick="document.querySelectorAll(\'img\').forEach(i=>i.src=i.dataset.stem+\'.png\')">2× PNG</button>'
        ' · Open Original SVG/PNG beneath each compact figure.</p><main>' + ''.join(cards) + '</main>')
    print(json.dumps({'ok': True, 'reports': len(results), 'figures': len(cards), 'output': str(output)}))


if __name__ == '__main__':
    main()
