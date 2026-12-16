from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..pie_contract import has_pie_layer, is_pie_style, pie_input, pie_style_tokens
from ..web_style import WEB_FAMILIES, WEB_HOST_GRIDS, WEB_RIGHT_LEGEND, validate_web_figure, web_layer_visible
from .style_runtime import normalize_style_tokens


def apply_figure_config(fig, info: Mapping) -> bool:
    """Apply a YAML figure block to a Figure instance."""
    if not isinstance(info, Mapping):
        raise TypeError("from_dict expects a mapping/dict")

    fig._setup_status = "pending"
    fig._setup_error = None

    try:
        if "legend" in info:
            raise ValueError("Figure-level legend is not supported; declare items on layers and overall layout under frame.<axes>.legend")
        if "name" in info:
            fig.name = info["name"]

        if "yaml_dir" in info:
            fig._yaml_dir = info.get("yaml_dir")
        elif "_yaml_dir" in info:
            fig._yaml_dir = info.get("_yaml_dir")
        elif "yaml_path" in info:
            try:
                fig._yaml_dir = str(Path(info.get("yaml_path")).expanduser().resolve().parent)
            except Exception:
                pass

        if "debug" in info:
            fig.debug = info["debug"]
            try:
                fig.logger.debug("Loading plot -> {} in debug mode".format(fig.name))
            except Exception:
                pass

        fig._enable = info.get("enable", True)
        if not fig._enable:
            fig._setup_status = "disabled"
            return False

        fig_type = str(info.get("type", "") or "").strip()
        if fig_type:
            # Every `type:` is lowered to layers before rendering. One still
            # here means the expansion failed and the reason was logged
            # upstream -- and the figure would otherwise render as whatever
            # the default card draws with no layers: a blank page, reported
            # as a success.
            raise ValueError(
                "figure '{}' still carries type: {} at render time, so its "
                "expansion into layers did not happen. The reason was reported "
                "when the config was loaded; `jplot explain {}` shows the "
                "slots this type expects.".format(fig.name, fig_type, fig_type)
            )

        fig._pie_input = pie_input(info, fig.config, styles=fig.jpstyles) if has_pie_layer(info) else None
        fig._interaction_payload = None
        if fig._pie_input is not None:
            style_tokens = pie_style_tokens(info)
        else:
            style_tokens = normalize_style_tokens(info.get('style', ['a4paper_2x1']))
            if is_pie_style(style_tokens):
                raise ValueError(f'style {style_tokens!r} requires method: pie')
        family = style_tokens[0]
        variant = style_tokens[1] if len(style_tokens) > 1 else 'rect'
        interaction = fig.config.get('output', {}).get('interaction', False)
        fig._web_right = validate_web_figure(info, family, variant, interaction=interaction)
        fig._web_grid = info.get('web_grid', 'legacy')
        fig._web_preset = info.get('web_preset')
        fig._web_panel_layout = info.get('web_layout')
        fig._web_rect = family in WEB_FAMILIES and variant in ('rect', 'rectcmap')
        fig._web_layout = fig._web_rect and (fig._web_grid in WEB_HOST_GRIDS or fig._web_right or variant == 'rectcmap')
        legend = (info.get('frame') or {}).get('ax', {}).get('legend')
        legend_options = legend if isinstance(legend, dict) else {}
        fig._web_header_legend = (fig._web_panel_layout != WEB_RIGHT_LEGEND
                                  and not ({'loc', 'bbox_to_anchor'} & legend_options.keys()))
        if fig._web_preset == 'diagnostic' and 'bbox_to_anchor' not in legend_options:
            fig._web_header_legend = True
        fig._web_header_auto_columns = not ({'ncol', 'ncols'} & legend_options.keys())
        fig._web_marks = [] if fig._web_rect and interaction else None
        fig._web_bars = []
        fig._web_cells = []
        fig._web_histograms = []
        fig._web_tick_anchors = {}
        if family == "publication_2x1":
            fig._publication_orientation = (info.get("frame") or {}).get("axc", {}).get("orientation")
        fig.style = style_tokens
        if 'web_vertical_fit' in info:
            fig._geometry['vertical_fit'] = info['web_vertical_fit']
        is_web = style_tokens[0] in WEB_FAMILIES
        if is_web and 'dpi' not in fig.config.get('output', {}):
            fig.dpi = fig.frame['figure']['dpi']
        fig.logger.debug("Figure style loaded")
        if style_tokens and "gambit" in str(style_tokens[0]).lower():
            fig.mode = "gambit"

        if "frame" in info:
            fig.frame = info["frame"]
        if family == "publication_2x1":
            from .publication.render import prepare

            prepare(fig, info.get("frame") or {})
        fig.logger.debug("Figure frame information loaded")

        import matplotlib.pyplot as plt

        if "figure" not in (fig.frame or {}):
            # A card may leave the figure size to be solved from the data
            # (the correlation matrix does).  Say so, rather than letting a
            # bare KeyError('figure') read as a corrupt config.
            raise KeyError(
                "style {} carries no Frame.figure: this card's figure size is "
                "solved from the data, so it can only be rendered through the "
                "figure type that runs the solve.".format(style_tokens)
            )
        from ..font_runtime import rc_font_settings
        import matplotlib as mpl
        with mpl.rc_context(rc_font_settings(fig._font_card)):
            fig.fig = plt.figure(**fig.frame["figure"])
        # An interactive backend sizes the figure to whole window pixels: the
        # macosx one calls set_size_inches(round(w * 100) / 100, ...) while it
        # builds the manager, so a size of 3.377953 in is saved as 3.37.  On an
        # authored card figsize is already a round number and nothing moves; on
        # a solved card it silently costs 0.2 mm of width, which is enough to
        # stop the correlation panel being exactly square.  Restate the size the
        # card asked for, without forwarding it back to the window.
        figsize = fig.frame["figure"].get("figsize")
        if figsize is not None:
            fig.fig.set_size_inches(*(float(v) for v in figsize), forward=False)

        if fig.print:
            try:
                if isinstance(fig.frame.get("axes"), dict):
                    fig.frame["axes"].pop("axlogo", None)
                fig.frame.pop("axlogo", None)
            except Exception:
                pass

        with mpl.rc_context(rc_font_settings(fig._font_card)):
            fig.load_axes()
        if is_web:
            fig.ax.set_prop_cycle(color=fig._geometry['colors'])
        if fig._web_right:
            from .web_rect_runtime import setup_right_axis

            setup_right_axis(fig)

        if "layers" in info:
            fig.layers = [layer for layer in info["layers"] if web_layer_visible(layer)] if fig._web_rect else info["layers"]
        elif getattr(fig, "_default_layers", None):
            fig.layers = fig._default_layers

        fig._setup_status = "ok"
        return True
    except Exception as e:
        if fig.logger:
            try:
                import traceback

                fig.logger.error(
                    "Failed to configure figure '{}': {}".format(
                        getattr(fig, "name", "<noname>"), e
                    )
                )
                fig.logger.debug(traceback.format_exc())
            except Exception:
                pass
        fig._setup_status = "failed"
        fig._setup_error = e
        return False
