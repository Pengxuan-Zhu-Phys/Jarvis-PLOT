"""Font-card defaults at the style/render boundary, without data side effects."""
from __future__ import annotations

from copy import deepcopy


def text_settings(role, card):
    from .fonts import match_font, resolve_role
    settings = resolve_role(role, card=card)
    family = match_font(settings['family'], settings['weight'], settings['style'])['family']
    result = {'fontfamily': family, 'fontweight': settings['weight'],
              'fontstyle': settings['style'], 'math_fontfamily': settings['math_fontfamily']}
    if settings['size_pt'] is not None:
        result['fontsize'] = settings['size_pt']
    return result


def rc_font_settings(card):
    """Use a scoped creation/render default, never persist global rc changes."""
    from .fonts import match_font, resolve_role
    text = resolve_role('text', card=card)
    family = match_font(text['family'], text['weight'], text['style'])['family']
    result = {'font.family': [family], 'font.weight': text['weight'],
              'font.style': text['style'], 'mathtext.fontset': card['math']['fontset']}
    if text['size_pt'] is not None:
        result['font.size'] = text['size_pt']
    return result


_FONT_ALIASES = (('fontfamily', 'family'), ('fontsize', 'size'),
                 ('fontweight', 'weight'), ('fontstyle', 'style'))


def prepare_font_overrides(base, override):
    """Remove inherited aliases when a local Text setting owns that property."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        return
    if 'fontproperties' in override:
        for group in _FONT_ALIASES:
            for key in group:
                base.pop(key, None)
        base.pop('math_fontfamily', None)
    for group in _FONT_ALIASES:
        if any(key in override and not (key == 'style' and isinstance(override[key], dict)) for key in group):
            for key in group:
                base.pop(key, None)
    for key, value in override.items():
        if isinstance(value, dict):
            prepare_font_overrides(base.get(key), value)
    if 'fontsize' in override and isinstance(base.get('prop'), dict):
        explicit_prop = override.get('prop')
        if not isinstance(explicit_prop, dict) or 'size' not in explicit_prop:
            base['prop'].pop('size', None)


def merge_text_settings(base, override):
    result = deepcopy(base)
    prepare_font_overrides(result, override)
    result.update(override or {})
    return result


def explicit_role_settings(role, card):
    """Only persisted role fields are global overrides; family aliases are defaults."""
    fields = getattr(card, 'overrides', {}).get('roles', {}).get(role, {})
    settings = text_settings(role, card)
    names = {'family': 'fontfamily', 'weight': 'fontweight', 'style': 'fontstyle', 'size_pt': 'fontsize'}
    return {names[key]: settings[names[key]] for key, value in fields.items()
            if key in names and value is not None and names[key] in settings}


def styled_text_settings(node, role, card):
    result = merge_text_settings(text_settings(role, card), node)
    return merge_text_settings(result, explicit_role_settings(role, card))


def prepare_frame_fonts(base, override, card):
    """Default new YAML axes and appended text, while local properties win."""
    result = deepcopy(override)
    names = {name for name, value in result.items()
             if name not in {'figure', 'axes', 'axlogo'} and isinstance(value, dict)}
    names.update(name for name in result.get('axes', {}) if name != 'axlogo')
    missing = names - base.keys()
    if missing:
        defaults = {'axes': {name: {} for name in missing}}
        apply_font_defaults(defaults, {}, card)
        for name in missing:
            base[name] = defaults[name]
    for name, value in result.items():
        if isinstance(value, dict) and isinstance(value.get('text'), list):
            role = 'caption' if name == 'axlogo' else 'text'
            value['text'] = [merge_text_settings(text_settings(role, card), entry)
                             for entry in value['text']]
    return result


def apply_font_defaults(frame, style, card):
    """Fill style gaps, apply explicit user role fields, then allow YAML overrides."""
    from .fontsys.resolver import match_scope

    with match_scope():
        _apply_font_defaults(frame, style, card)


def _apply_font_defaults(frame, style, card):
    for name in frame.get('axes', {}):
        if name != 'axlogo':
            frame.setdefault(name, {})
    def apply(node, role):
        merged = styled_text_settings(node, role, card)
        node.clear()
        node.update(merged)
    for name, node in frame.items():
        if name in {'figure', 'axes'} or not isinstance(node, dict):
            continue
        if name == 'axlogo':
            for entry in node.get('text', []):
                apply(entry, 'caption')
            continue
        if 'title_params' in node or name in frame.get('axes', {}):
            apply(node.setdefault('title_params', {}), 'title')
            apply(node.setdefault('subtitle_params', {}), 'caption')
        colorbar = name.startswith('axc') and name != 'axcorr'
        if name != 'axcorr' and not colorbar:
            labels = node.get('labels', {})
            for key in ('xlabel', 'ylabel', 'leftstyle', 'rightstyle', 'bottomstyle'):
                if key in labels or (key in {'xlabel', 'ylabel'} and name != 'axtri'):
                    apply(labels.setdefault(key, {}), 'axis_label')
            if labels or name != 'axtri':
                node['labels'] = labels
        if name.startswith('axc') and name != 'axcorr':
            apply(node.setdefault('label', {}), 'axis_label')
            apply(node.setdefault('offset_text', {}), 'tick')
        ticks = node.setdefault('ticks', {})
        if name == 'axtri':
            for key in ('bottomticklables', 'leftticklables', 'rightticklables'):
                apply(ticks.setdefault(key, {}), 'tick')
        else:
            from .fonts import match_font, resolve_role
            tick = resolve_role('tick', card=card)
            explicit = getattr(card, 'overrides', {}).get('roles', {}).get('tick', {})
            both = ticks.setdefault('both', {})
            family = match_font(tick['family'], tick['weight'], tick['style'])['family']
            if 'family' in explicit:
                both['labelfontfamily'] = family
                for key in ('major', 'minor'):
                    if 'labelfontfamily' in ticks.get(key, {}):
                        ticks[key]['labelfontfamily'] = family
                for key in ('x', 'y'):
                    if 'labelfamily' in ticks.get(key, {}):
                        ticks[key]['labelfamily'] = family
            else:
                both.setdefault('labelfontfamily', family)
            if explicit.get('size_pt') is not None:
                for key in ('both', 'major', 'minor'):
                    ticks.setdefault(key, {})['labelsize'] = tick['size_pt']
            elif tick['size_pt'] is not None:
                both.setdefault('labelsize', tick['size_pt'])
        for entry in node.get('text', []):
            apply(entry, 'text')
        legend = None if name == 'axcorr' else node.setdefault('legend', {'enabled': False})
        if isinstance(legend, dict):
            legend.update(legend_defaults(legend, card))
    corrplot = style.get('corrplot')
    if isinstance(corrplot, dict):
        corrplot['__corr_fonts__'] = {role: text_settings(role, card) for role in ('tick', 'annotation')}
    dynesty = style.get('dynesty_runplot')
    if isinstance(dynesty, dict):
        apply(dynesty.setdefault('evidence_summary_text_kwargs', {}), 'annotation')
    _expand_aliases(frame)
    if isinstance(style, dict):
        _expand_aliases(style)


def figure_family(value):
    """Legacy cards use Matplotlib's generic sans. Only @sans requests the Jarvis alias."""
    return "sans-serif" if value == "sans" else value


def _expand_aliases(node):
    """Replace @alias family names. Literal families keep their own precedence."""
    if isinstance(node, dict):
        for key in ('fontfamily', 'family', 'labelfontfamily', 'labelfamily'):
            value = node.get(key)
            if isinstance(value, str):
                value = node[key] = figure_family(value)
                from .fonts import alias_of, match_font
                if alias_of(value):
                    weight = node.get('fontweight', node.get('weight', 'normal'))
                    style = node.get('fontstyle', node.get('style', 'normal'))
                    if isinstance(style, dict):
                        style = 'normal'
                    node[key] = match_font(value, weight, style)['family']
            elif isinstance(value, list):
                from .fonts import alias_of, match_font
                node[key] = [match_font(item)['family'] if isinstance(item, str) and alias_of(item) else item
                             for item in map(figure_family, value)]
        for value in node.values():
            _expand_aliases(value)
    elif isinstance(node, list):
        for item in node:
            _expand_aliases(item)


def legend_defaults(config, card):
    """Only font kwargs; enabling and layout remain owned by the legend card."""
    from .fonts import match_font, resolve_role
    role = resolve_role('legend', card=card)
    family = match_font(role['family'], role['weight'], role['style'])['family']
    prop = {'family': family, 'weight': role['weight'], 'style': role['style'],
            'math_fontfamily': role['math_fontfamily']}
    if role['size_pt'] is not None:
        prop['size'] = role['size_pt']
    existing = config.get('prop') if isinstance(config, dict) else None
    if isinstance(existing, dict):
        prop = merge_text_settings(prop, existing)
    elif existing is not None:
        from matplotlib.font_manager import FontProperties
        prop = FontProperties._from_any(existing).copy()
        for key, value in explicit_role_settings('legend', card).items():
            getattr(prop, 'set_' + key.replace('font', '', 1))(value)
        return {'prop': prop}
    explicit = explicit_role_settings('legend', card)
    aliases = {'fontfamily': 'family', 'fontweight': 'weight', 'fontstyle': 'style', 'fontsize': 'size'}
    prop = merge_text_settings(prop, {aliases[k]: v for k, v in explicit.items()})
    return {'prop': prop}


def pin_figure_fonts(figure, frame=None, card=None):
    """Give named text fonts their actual face, including non-first TTC faces."""
    from matplotlib.text import Text
    if frame is not None and card is not None:
        from .fonts import resolve_role
        tick = resolve_role('tick', card=card)
        for name, axes in ((name, axes) for name, axes in getattr(figure, '_jarvis_axes', {}).items()
                           if name != 'axlogo'):
            target = axes.ax if hasattr(axes, 'ax') else axes
            for axis_name, axis in (('x', target.xaxis), ('y', target.yaxis)):
                axis_config = ((frame.get(name) or {}).get('ticks') or {}).get(axis_name, {}) or {}
                for label in [*axis.get_ticklabels(minor=False), *axis.get_ticklabels(minor=True)]:
                    if not {'fontweight', 'weight'} & axis_config.keys():
                        label.set_fontweight(tick['weight'])
                    if not {'fontstyle', 'style'} & axis_config.keys():
                        label.set_fontstyle(tick['style'])
                    if 'math_fontfamily' not in axis_config:
                        label.set_math_fontfamily(tick['math_fontfamily'])
                offset_config = (frame.get(name) or {}).get('offset_text') or {}
                offset = axis.offsetText
                if not {'fontweight', 'weight', 'fontproperties'} & offset_config.keys():
                    offset.set_fontweight(tick['weight'])
                if not {'fontstyle', 'style', 'fontproperties'} & offset_config.keys():
                    offset.set_fontstyle(tick['style'])
                if not {'math_fontfamily', 'fontproperties'} & offset_config.keys():
                    offset.set_math_fontfamily(tick['math_fontfamily'])
    from .fontsys.decision import require_face
    from .fonts import alias_of

    # One render reuses a validated face. The map dies with this call, so the
    # next render resolves again and sees a replaced or deleted file.
    resolved_faces: dict[tuple, dict] = {}
    for artist in figure.findobj(Text):
        # Tick labels can still be empty here. Pin them anyway: a later layout
        # pass fills the text and would otherwise open a raw TTC at small sizes.
        prop = artist.get_fontproperties().copy()
        families = prop.get_family()
        if prop.get_file() is None and len(families) == 1 and families[0]:
            family = figure_family(families[0])
            weight, style = prop.get_weight(), prop.get_style()
            face_key = (str(family), str(weight), str(style))
            found = resolved_faces.get(face_key)
            if found is None:
                # A failed resolution raises. The artist keeps its previous file,
                # and the caller must not save over a successful export.
                found = require_face(family, weight, style, renderer="figure")
                resolved_faces[face_key] = found
            if alias_of(family) and found.get("family"):
                prop.set_family(found["family"])
            prop.set_file(found["file"])
            artist.set_fontproperties(prop)


_FOREST_SIZES = {'title_pt': 'title', 'header_pt': 'axis_label', 'label_pt': 'text',
                 'detail_pt': 'text', 'stats_pt': 'annotation', 'tick_pt': 'tick',
                 'footer_pt': 'caption', 'meta_pt': 'caption'}


def forest_typography_defaults(typography, override, card):
    """Keep role data beside native size slots, before physical measurement.

    A packaged ``@alias`` becomes the selected family here, so measurement,
    artists, and a later change to that alias share one concrete face.
    An explicit family name in the style card or the caller's override stays.
    """
    from .fonts import alias_of, match_font, resolve_role
    result = deepcopy(typography)
    text = resolve_role('text', card=card)
    result.setdefault('family', text['family'])
    for key, role in _FOREST_SIZES.items():
        size = resolve_role(role, card=card)['size_pt']
        explicit = getattr(card, 'overrides', {}).get('roles', {}).get(role, {})
        if size is not None and ('size_pt' in explicit or key not in result):
            result[key] = size
    result.update(override)
    family = result.get('family')
    if isinstance(family, str) and alias_of(family):
        result['family'] = match_font(family, text['weight'], text['style'])['family']
    return result


def forest_role_data(typography, override, card):
    from .fonts import match_font, resolve_role
    roles = {role: resolve_role(role, card=card) for role in card['roles']}
    for role, settings in roles.items():
        explicit = getattr(card, 'overrides', {}).get('roles', {}).get(role, {})
        if 'family' in override or 'family' not in explicit:
            settings['family'] = typography['family']
        settings['family'] = match_font(settings['family'], settings['weight'], settings['style'])['family']
    return roles


def forest_font_properties(typography, role, size, weight=None, *, style=None):
    from .forest_text import font_properties
    settings = typography.get('_font_roles', {}).get(role, {})
    prop = font_properties(size, settings.get('family', typography['family']),
                           weight if weight is not None else settings.get('weight', 'normal'),
                           style=style if style is not None else settings.get('style', 'normal'))
    if settings.get('math_fontfamily'):
        prop.set_math_fontfamily(settings['math_fontfamily'])
    return prop
