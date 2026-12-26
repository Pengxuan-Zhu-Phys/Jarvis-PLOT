"""Font defaults must match actual artists, measurements and local overrides."""
from copy import deepcopy
from types import SimpleNamespace

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from jarvisplot.Figure.figure import Figure
from jarvisplot.Figure.legend_runtime import apply_legend
from jarvisplot.fonts import load_font_card, update_font_card
from jarvisplot.forest_text import text_metrics_mm


@pytest.fixture(autouse=True)
def portable_card(tmp_path, monkeypatch):
    monkeypatch.setenv('JARVIS_HOME', str(tmp_path / 'jarvis'))
    update_font_card('families.sans', 'DejaVu Sans')


def standard_figure(info):
    figure = Figure()
    figure.logger = SimpleNamespace(**{key: lambda *a, **k: None for key in ('debug', 'info', 'warning', 'error')})
    figure.jpstyles = {'test': {'rect': {
        'Frame': {'figure': {'figsize': [4, 3]}, 'axes': {'ax': {'rect': [.15, .2, .8, .7]}},
                  'ax': {'title_params': {'fontsize': 9},
                         'labels': {'x': '$x$', 'y': 'Response', 'xlabel': {'fontsize': 6}, 'ylabel': {'fontsize': 6}, 'ylabel_coords': {'x': -.1, 'y': .5}},
                         'ticks': {'both': {'labelsize': 5}},
                         'legend': {'enabled': False, 'fontsize': 5}}},
        'Style': {},
    }}}
    assert figure.from_dict({'name': 'fonts', 'style': ['test'], **info}), figure._setup_error
    return figure


def test_standard_actual_roles_local_aliases_and_scoped_math_default():
    update_font_card('roles.text.size_pt', 11)
    update_font_card('roles.title.size_pt', 12)
    update_font_card('roles.legend.size_pt', 8)
    update_font_card('roles.tick.style', 'italic')
    update_font_card('math.fontset', 'dejavusans')
    with mpl.rc_context({'mathtext.fontset': 'cm', 'font.family': ['STIXGeneral'], 'font.size': 17}):
        figure = standard_figure({'frame': {'ax': {
            'title': r'$\rho$ title', 'title_params': {'family': 'STIXGeneral', 'size': 10, 'weight': 'normal'},
            'legend': {'fontsize': 6, 'prop': {'math_fontfamily': 'stix'}},
            'text': [{'x': .5, 'y': .5, 's': 'Default body'},
                     {'x': .5, 'y': .25, 's': 'Explicit body', 'family': 'STIXGeneral', 'size': 13}],
        }}})
        ax = figure.axes['ax']
        line, = ax.plot(x=[0, 1], y=[0, 1])
        legend = apply_legend(ax, {**figure.frame['ax']['legend'], 'enabled': True}, {'@layer:0': line},
                              layer_specs=[{'legend': {'object': 'line', 'label': '$x$ line'}}])
        # Render's layer legend pass should leave this explicit test legend.
        figure.frame['ax']['legend']['enabled'] = False
        figure.render()
        figure.fig.canvas.draw()
        title = next(text for text in ax.texts if text.get_text().endswith(' title'))
        body = next(text for text in ax.texts if text.get_text() == 'Default body')
        explicit = next(text for text in ax.texts if text.get_text() == 'Explicit body')
        assert title.get_fontfamily() == ['STIXGeneral'] and title.get_fontsize() == 10
        assert title.get_fontweight() == 'normal'
        assert title.get_math_fontfamily() == 'dejavusans'
        assert body.get_fontfamily() == ['DejaVu Sans'] and body.get_fontsize() == 11
        assert explicit.get_fontfamily() == ['STIXGeneral'] and explicit.get_fontsize() == 13
        assert ax.xaxis.label.get_fontfamily() == ['STIXGeneral'] and ax.xaxis.label.get_fontsize() == 6
        assert ax.get_xticklabels()[0].get_fontstyle() == 'italic'
        assert legend.get_texts()[0].get_fontsize() == 6
        assert legend.get_texts()[0].get_fontfamily() == ['DejaVu Sans']
        assert legend.get_texts()[0].get_math_fontfamily() == 'stix'
        assert all(artist.get_fontproperties().get_file() for artist in (title, body, explicit, ax.xaxis.label))
        assert mpl.rcParams['mathtext.fontset'] == 'cm'
        assert mpl.rcParams['font.family'] == ['STIXGeneral']
        assert mpl.rcParams['font.size'] == 17
        plt.close(figure.fig)


def test_new_yaml_numbered_axes_receive_role_defaults():
    update_font_card('roles.axis_label.size_pt', 7)
    update_font_card('roles.title.size_pt', 10)
    figure = standard_figure({'frame': {
        'axes': {'ax1': {'rect': [.2, .25, .2, .2]}},
        'ax1': {'labels': {'x': 'New axis', 'y': 'New value', 'ylabel': {'fontsize': 8}}},
    }})
    figure.render()
    assert figure.axes['ax1'].xaxis.label.get_fontfamily() == ['STIXGeneral']
    assert figure.axes['ax1'].xaxis.label.get_fontsize() == 7
    assert figure.axes['ax1'].yaxis.label.get_fontsize() == 8
    plt.close(figure.fig)


def test_correlation_solve_measures_explicit_fonts_and_renderer_uses_card_roles():
    from jarvisplot.core_assets import load_styles
    from jarvisplot.core_runtime import _corr_card, _corr_tick_sizes, _solve_corr_square
    from jarvisplot.Figure.corr_layout import measure_text_mm
    from jarvisplot.Figure.correlation_runtime import correlation
    from jarvisplot.Figure.corrplot_runtime import draw_corrplot
    figure = Figure()
    styles = load_styles(figure.load_path)
    styles['corrplot']['matrix']['Geometry']['margin']['fit'] = True
    info = {'style': ['corrplot', 'matrix'], 'frame': {
        'axcorr': {'ticks': {'both': {'labelfontfamily': 'STIXGeneral', 'labelsize': 9}}},
        'axccorr': {'label': {'ylabel': '$\\rho$', 'family': 'DejaVu Sans', 'size': 8}},
    }}
    original = deepcopy(info)
    card = _corr_card(SimpleNamespace(style=styles), info)
    assert not {'labels', 'legend'} & card['Frame']['axcorr'].keys()
    label_size, _, family, _ = _corr_tick_sizes(card)
    assert label_size == 9 and family.get_family() == ['STIXGeneral']
    names = ['Longer variable name one', 'Another variable name']
    geometry, solved = _solve_corr_square(card, info, card['Style']['corrplot'], names, 'axcorr')
    widest = max(measure_text_mm(name, size_pt=9, family=family)[0] for name in names)
    assert geometry.width_mm > widest + geometry.panel_mm
    assert info == original
    figure.logger = SimpleNamespace(**{key: lambda *a, **k: None for key in ('debug', 'info', 'warning', 'error')})
    figure.jpstyles = styles
    from jarvisplot.legend_cards import merge_legend_settings
    assert figure.from_dict({'name': 'corr-fonts', 'style': info['style'],
                            'frame': merge_legend_settings(info['frame'], solved), 'layers': []})
    figure.render()
    tick = figure.axes['axcorr'].get_yticklabels()[0]
    assert tick.get_fontfamily() == ['STIXGeneral'] and tick.get_fontsize() == 9
    actual = text_metrics_mm(names[0], 9, 'unused', 'normal', prop=tick.get_fontproperties())[0]
    assert measure_text_mm(names[0], size_pt=9, family=family)[0] == pytest.approx(actual)
    ax = figure.axes['axcorr'].ax
    table = correlation(pd.DataFrame({'a': [1, 2, 4], 'b': [3, 2, 1]}), {'columns': ['a', 'b']})
    draw_corrplot(ax, __df__=table, method='number', __corr_fonts__=card['Style']['corrplot']['__corr_fonts__'])
    assert all(text.get_fontfamily() == ['STIXGeneral'] for text in ax.texts)
    plt.close(figure.fig)


def test_explicit_offset_text_survives_tick_defaults():
    from jarvisplot.font_runtime import pin_figure_fonts
    update_font_card('roles.tick.weight', 'bold')
    figure, ax = plt.subplots()
    ax.yaxis.offsetText.set_text('$10^3$')
    ax.yaxis.offsetText.set(fontweight='normal', fontstyle='italic', math_fontfamily='stix')
    figure._jarvis_axes = {'axc': ax}
    pin_figure_fonts(figure, {'axc': {'offset_text': {'fontweight': 'normal', 'fontstyle': 'italic', 'math_fontfamily': 'stix'}}}, load_font_card())
    assert ax.yaxis.offsetText.get_fontweight() == 'normal'
    assert ax.yaxis.offsetText.get_fontstyle() == 'italic'
    assert ax.yaxis.offsetText.get_math_fontfamily() == 'stix'
    plt.close(figure)


def test_missing_helvetica_uses_actual_similar_font_for_standard_artists(monkeypatch):
    from matplotlib import font_manager
    from jarvisplot.forest_text import font_path
    update_font_card('families.sans', 'Helvetica')
    original = font_manager.findfont
    unavailable = {'Helvetica', 'Arial', 'Liberation Sans', 'Nimbus Sans'}
    def missing_fonts(properties, *args, **kwargs):
        if unavailable.intersection(font_manager.FontProperties._from_any(properties).get_family()):
            raise ValueError('Simulated missing font')
        return original(properties, *args, **kwargs)
    monkeypatch.setattr(font_manager, 'findfont', missing_fonts)
    font_path.cache_clear()
    figure = standard_figure({'frame': {'ax': {'title': 'Fallback title',
        'text': [{'x': .5, 'y': .5, 's': 'Fallback body'}]}}})
    try:
        figure.render()
        figure.fig.canvas.draw()
        for artist in figure.axes['ax'].texts:
            assert artist.get_fontfamily() == ['DejaVu Sans']
            assert 'DejaVuSans' in artist.get_fontproperties().get_file()
    finally:
        plt.close(figure.fig)
        font_path.cache_clear()


def test_ttc_metadata_logs_keep_other_diagnostics_threads_and_exception_cleanup(caplog):
    import logging
    from threading import Thread
    from loguru import logger
    from jarvisplot.forest_text import _ttc_metadata_logs

    head = logging.getLogger('fontTools.ttLib.tables._h_e_a_d')
    post = logging.getLogger('fontTools.ttLib.tables._p_o_s_t')
    original = [(target.level, tuple(target.filters)) for target in (head, post)]
    timestamp = "'%s' timestamp seems very low; regarding as unix timestamp"
    debug = []
    sink = logger.add(lambda message: debug.append(message.record), level='DEBUG',
                      filter=lambda record: record['extra'].get('module') == 'JarvisPLOT.Fonts')
    try:
        with pytest.raises(RuntimeError, match='broken font'):
            with _ttc_metadata_logs('example.ttc'):
                head.warning(timestamp, 'created')
                post.warning('%d extra bytes in post.stringData array', 1)
                post.warning('%d extra bytes in post.stringData array', 2)
                post.warning('not enough data in post.stringData array')
                head.error('glyph table is unreadable')
                other = Thread(target=head.warning, args=(timestamp, 'created'))
                other.start()
                other.join()
                raise RuntimeError('broken font')
        messages = [record.getMessage() for record in caplog.records]
        assert messages.count(timestamp % 'created') == 1  # Only the other thread.
        assert '1 extra bytes in post.stringData array' not in messages
        assert '2 extra bytes in post.stringData array' in messages
        assert 'not enough data in post.stringData array' in messages
        assert 'glyph table is unreadable' in messages
        assert len(debug) == 2
        assert all(record['level'].name == 'DEBUG' and 'example.ttc' in record['message'] for record in debug)
        assert [(target.level, tuple(target.filters)) for target in (head, post)] == original
        head.warning(timestamp, 'created')
        assert [record.getMessage() for record in caplog.records].count(timestamp % 'created') == 2
    finally:
        logger.remove(sink)


def test_ttc_small_caption_direct_canvas_draw_keeps_native_outline(caplog):
    from pathlib import Path
    from matplotlib.ft2font import FT2Font
    from jarvisplot.fonts import match_font
    from jarvisplot.forest_text import font_path, font_properties
    match = match_font('Helvetica')
    if Path(match['path']).suffix.lower() != '.ttc':
        pytest.skip('Installed TTC face required for macOS hint-program regression')
    font_path.cache_clear()
    caplog.clear()
    figure, ax = plt.subplots(dpi=100)
    prop = font_properties(4, 'Helvetica')
    assert FT2Font(prop.get_file()).family_name == match['family']
    ax.text(.1, .2, '       Powered by', fontproperties=prop)
    try:
        with mpl.rc_context({'text.hinting': 'default'}):
            figure.canvas.draw()
        assert not any(
            record.name.startswith('fontTools.') and (
                'regarding as unix timestamp' in record.getMessage()
                or record.getMessage() == '1 extra bytes in post.stringData array'
            ) for record in caplog.records
        )
    finally:
        plt.close(figure)
        font_path.cache_clear()


def test_forest_role_measurements_render_and_explicit_native_family(tmp_path):
    from jarvisplot.Figure.forest_runtime import ForestFigure
    from jarvisplot.Figure.data_pipelines import DataContext, SharedContent
    from jarvisplot.forest_contract import appearance
    from jarvisplot.fonts import match_font
    update_font_card('roles.text.weight', 'bold')
    info = {'name': 'forest-fonts', 'type': 'forest', 'data': 'rows',
            'title': {'text': 'Role title', 'fontsize': 8},
            'description': {'text': '$p_T$ caption', 'math': True},
            'forest': {'geometry': {'footer_mm': 30}},
            'columns': [{'field': 'label', 'label': 'Group', 'role': 'row_name'},
                        {'field': 'n', 'label': 'N', 'role': 'right', 'fontweight': 'bold'}]}
    figure = ForestFigure()
    figure.jpstyles = {'forest': {'swiss_column': appearance(info)[3]}}
    figure.config = {'output': {'dir': str(tmp_path), 'formats': [], 'dpi': 160}}
    figure.context = DataContext(SharedContent())
    rows = pd.DataFrame([{'row': '1', 'label': 'Alpha', 'n': '1234', 'estimate': 1, 'lower': 0, 'upper': 2}])
    figure.context.register('rows', lambda shared: rows)
    with mpl.rc_context({'mathtext.fontset': 'cm'}):
        assert figure.from_dict(info)
        figure.render()
        ax = figure.axes['ax']
        artist = next(text for text in ax.texts if text.get_text() == 'Alpha')
        right = next(text for text in ax.texts if text.get_text() == '1234')
        header = next(text for text in ax.texts if text.get_text() == 'Group')
        # Packaged forest text follows @sans. This module's fixture maps that
        # alias to DejaVu Sans, so the artist must follow the alias, not a
        # literal Helvetica left behind in the style card.
        family = match_font('@sans', 'bold')['family']
        assert artist.get_fontfamily() == [family] and artist.get_fontweight() == 'bold'
        assert right.get_fontfamily() == [family] and right.get_fontweight() == 'bold'
        assert header.get_fontfamily() == [family] and header.get_fontweight() == 'normal'
        measured = text_metrics_mm('1234', right.get_fontsize(), 'unused', 'normal', prop=right.get_fontproperties())[0]
        assert figure.forest_layout['columns'][1]['content_width_mm'] == pytest.approx(measured)
        assert next(text for text in ax.texts if text.get_gid() == 'forest-description-00').get_math_fontfamily() == 'stix'
        assert mpl.rcParams['mathtext.fontset'] == 'cm'
    plt.close(figure.fig)
    override = deepcopy(info)
    override['forest']['typography'] = {'family': 'DejaVu Sans', 'header_pt': 6.1}
    fonts = appearance(override)[1]
    assert all(role['family'] == 'DejaVu Sans' for role in fonts['_font_roles'].values())
    assert fonts['header_pt'] == 6.1
    update_font_card('roles.axis_label.family', 'STIXGeneral')
    update_font_card('roles.axis_label.size_pt', 7)
    fonts = appearance(info)[1]
    assert fonts['_font_roles']['axis_label']['family'] == 'STIXGeneral'
    assert fonts['header_pt'] == 7
    fonts = appearance(override)[1]
    assert fonts['_font_roles']['axis_label']['family'] == 'DejaVu Sans'
    assert fonts['header_pt'] == 6.1


def test_style_fonts_win_over_packaged_defaults_and_yaml_wins_over_user_roles():
    from jarvisplot.font_runtime import apply_font_defaults, merge_text_settings
    from jarvisplot.fonts import font_card_payload
    frame = {'axes': {'ax': {}}, 'ax': {
        'title_params': {'family': 'STIXGeneral', 'weight': 'bold', 'size': 9},
        'ticks': {'both': {'labelfontfamily': 'STIXGeneral', 'labelsize': 7}},
        'legend': {'prop': {'family': 'STIXGeneral', 'weight': 'bold', 'size': 8}},
    }, 'axlogo': {'text': [{'s': 'Logo', 'family': 'STIXGeneral', 'weight': 'bold'}]}}
    apply_font_defaults(frame, {}, load_font_card())
    assert frame['axlogo']['text'][0]['family'] == 'STIXGeneral'
    assert frame['axlogo']['text'][0]['weight'] == 'bold'
    assert frame['ax']['title_params']['family'] == 'STIXGeneral'
    assert frame['ax']['legend']['prop']['family'] == 'STIXGeneral'
    assert frame['ax']['legend']['prop']['weight'] == 'bold'
    assert frame['ax']['ticks']['both']['labelfontfamily'] == 'STIXGeneral'
    frame['ax']['ticks']['major'] = {'labelfontfamily': 'STIXGeneral'}
    frame['ax']['ticks']['x'] = {'labelfamily': 'STIXGeneral'}
    update_font_card('roles.caption.family', 'DejaVu Sans')
    update_font_card('roles.caption.weight', 'normal')
    update_font_card('roles.tick.family', 'DejaVu Sans')
    apply_font_defaults(frame, {}, load_font_card())
    logo = frame['axlogo']['text'][0]
    assert logo['fontfamily'] == 'DejaVu Sans' and logo['fontweight'] == 'normal'
    assert frame['ax']['ticks']['major']['labelfontfamily'] == 'DejaVu Sans'
    assert frame['ax']['ticks']['x']['labelfamily'] == 'DejaVu Sans'
    explicit = merge_text_settings(logo, {'family': 'STIXGeneral', 'weight': 'bold'})
    assert explicit['family'] == 'STIXGeneral' and explicit['weight'] == 'bold'
    assert 'fontfamily' not in explicit and 'fontweight' not in explicit
    assert 'style card > packaged font card' in font_card_payload()['precedence']


def test_tick_pin_keeps_explicit_axis_text_properties():
    from jarvisplot.font_runtime import pin_figure_fonts
    update_font_card('roles.tick.weight', 'bold')
    figure, ax = plt.subplots()
    figure._jarvis_axes = {'ax': ax}
    label = ax.get_xticklabels()[0]
    label.set(fontweight='normal', fontstyle='italic', math_fontfamily='stix')
    frame = {'ax': {'ticks': {'x': {'fontweight': 'normal', 'fontstyle': 'italic', 'math_fontfamily': 'stix'}}}}
    pin_figure_fonts(figure, frame, load_font_card())
    assert label.get_fontweight() == 'normal'
    assert label.get_fontstyle() == 'italic'
    assert label.get_math_fontfamily() == 'stix'
    plt.close(figure)


def test_logo_style_font_and_face_reach_rendered_artist():
    from jarvisplot.core_assets import load_styles
    figure = Figure()
    figure.logger = SimpleNamespace(**{key: lambda *a, **k: None for key in ('debug', 'info', 'warning', 'error')})
    figure.jpstyles = load_styles(figure.load_path)
    logo = figure.jpstyles['a4paper_2x1']['rectcmap']['Frame']['axlogo']['text']
    for entry in logo:
        entry['fontfamily'] = 'DejaVu Sans'
    assert figure.from_dict({'name': 'logo-fonts', 'style': ['a4paper_2x1', 'rectcmap'], 'layers': []})
    figure.render()
    figure.fig.canvas.draw()
    title, caption = figure.axes['axlogo'].texts
    assert title.get_fontfamily() == ['DejaVu Sans'] and title.get_fontweight() == 'bold'
    assert caption.get_fontfamily() == ['DejaVu Sans'] and caption.get_fontweight() == 'normal'
    assert title.get_fontproperties().get_file() and caption.get_fontproperties().get_file()
    plt.close(figure.fig)


def test_embedded_font_messages_use_renderer_logger(monkeypatch, tmp_path):
    import logging
    from unittest.mock import Mock
    from jarvisplot.flowchart import FlowchartRenderer
    from jarvisplot.forest_text import _ttc_metadata_logs

    def render(self, target):
        with _ttc_metadata_logs('example.ttc'):
            logging.getLogger('fontTools.ttLib.tables._p_o_s_t').warning('1 extra bytes in post.stringData array')

    monkeypatch.setattr(FlowchartRenderer, "_render", render)
    logger = Mock()
    FlowchartRenderer({}, {}, logger=logger).render(tmp_path / "example.png")
    logger.debug.assert_called_once()
    logger.warning.assert_not_called()
