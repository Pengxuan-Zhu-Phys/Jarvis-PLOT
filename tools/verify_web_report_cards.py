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
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg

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
            checks[key] = {'size_px': second['size_px'], 'layers': len(second['marks']),
                           'histograms': histograms, 'native_data_and_styles_match': True,
                           'labels': {'x': second['xlabel'], 'y': second['ylabel'], 'legend': second['legend']},
                           'series': [{'name': mark['series'], 'method': mark['method'],
                                       'observations': len(mark['channels'].get('x', []))}
                                      for mark in second['marks']],
                           'reference_lines': [line for line in second['lines'] if line['linestyle'] == '--']}
            if key == 'bin_error_y5' and name == 'murdoch_rf_12_features':
                assert second['ylabels'] == ['0', '1']
            stem = f'{name}/compact/{key}'
            old = f'{name}/original/{key}'
            cards.append(f'<article><h3>{escape(name)} / {escape(key)}</h3>'
                         f'<img src="{stem}.svg" data-stem="{stem}" width="368" alt="{escape(key)}">'
                         f'<p><a href="{stem}.svg">SVG</a> · <a href="{stem}.png">2× PNG</a> · '
                         f'<a href="{old}.svg">Original SVG</a> · <a href="{old}.png">Original PNG</a></p></article>')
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
