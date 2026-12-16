#!/usr/bin/env python3
from copy import deepcopy
import gc
from typing import Optional, Mapping
import numpy as np 
import os, sys 
import pandas as pd 
import matplotlib as mpl
from types import MethodType

from .adapters_rect import StdAxesAdapter
from .adapters_ternary import TernaryAxesAdapter
from .method_registry import resolve_callable
from .style_runtime import apply_paper_major_ticks, normalize_style_tokens, resolve_style_bundle_payload
from .axis_titles import fit_axis_headings
from .config_runtime import apply_figure_config
from .design_runtime import draw_design_reference
from .legend_runtime import apply_legend
from ..legend_cards import merge_axes_legend, effective_axes_legend
from .layer_runtime import (
    load_layer_runtime_data as runtime_load_layer_runtime_data,
    release_layer_runtime_data as runtime_release_layer_runtime_data,
    render_layer as runtime_render_layer,
    separate_block_options,
)
from .layout_runtime import (
    apply_axis_endpoints,
    apply_auto_ticks,
    apply_axis_title,
    apply_grid,
    apply_manual_ticks,
    apply_tick_label_props,
    apply_tick_zorder,
    CORR_AXES,
    ensure_corr_axes,
    is_colorbar_ax,
    SIDE_AXES,
    ensure_rect_axes,
    ensure_numbered_rect_axes,
    has_manual_ticks,
    hide_log_minor_tick_labels,
    is_numbered_ax,
    is_rect_ax,
)
from .colorbar_runtime import (
    axc_color_config,
    layer_cmap_wins,
    axc_is_horizontal,
    collect_layer_color_range,
    layer_uses_color,
    precompute_colorbar_cb,
)
from ..utils.expression import eval_dataframe_expression
from ..utils.dataframes import polars_to_pandas
from ..utils.pathing import resolve_project_path
from ..memtrace import memtrace_checkpoint

import json
import time

try:
    import polars as pl
except Exception:
    pl = None




def _resolve_colorbar_tick_position(
    ticks_cfg: Mapping, default: str, *, horizontal: bool = False
) -> str:
    """Resolve a colorbar tick side from the merged JSON configuration.

    ``ticks_position`` is the explicit contract when present. Older cards
    only expressed the side through ``ticks.both.left/right``; preserve that
    form instead of letting the vertical default move those labels to the
    right.
    """
    raw_position = ticks_cfg.get("ticks_position")
    valid_positions = (
        {"top", "bottom", "both", "default", "none"}
        if horizontal
        else {"left", "right", "both", "default", "none"}
    )
    if raw_position is not None:
        position = str(raw_position).strip().lower()
        if position in valid_positions:
            return position

    both_cfg = ticks_cfg.get("both", {})
    if isinstance(both_cfg, Mapping):
        if horizontal:
            top = bool(both_cfg.get("top", False))
            bottom = bool(both_cfg.get("bottom", False))
            if top and not bottom:
                return "top"
            if bottom and not top:
                return "bottom"
            if top and bottom:
                return "both"
        else:
            left = bool(both_cfg.get("left", False))
            right = bool(both_cfg.get("right", False))
            if left and not right:
                return "left"
            if right and not left:
                return "right"
            if left and right:
                return "both"

    return default


def _resolve_jplot_version() -> str:
    """Share installed-version provenance with CLI and manuals."""
    from ..version import get_version
    return get_version()


def _savefig_metadata(fmt: str, extra=None) -> dict:
    """Build backend-friendly figure metadata for savefig."""
    version = _resolve_jplot_version()
    creator = "Jarvis-PLOT, powered by Jarvis-HEP"
    version_text = f"Jarvis-PLOT version: {version}"
    provenance_text = f"{creator}; {version_text}"
    fmt_key = str(fmt or "").lower().lstrip(".")
    metadata = {
        "Creator": creator,
        "Title": "Jarvis-PLOT figure",
        "Author": "Jarvis-PLOT",
    }

    if fmt_key in {"pdf", "ps", "eps"}:
        metadata["Subject"] = provenance_text
        metadata["Keywords"] = f"Jarvis-PLOT; Jarvis-HEP; {version_text}"
    elif fmt_key in {'svg', 'svgz'}:
        # SVG accepts Dublin Core keys, not PNG's arbitrary text chunks.
        metadata.pop('Author')
        metadata['Description'] = provenance_text
    else:
        metadata["Software"] = "Jarvis-PLOT"
        metadata["Description"] = provenance_text
        metadata["Comment"] = provenance_text
        metadata["Jarvis-PLOT version"] = version

    if isinstance(extra, dict):
        metadata.update(extra)
    return metadata


def _write_png_metadata(path: str, metadata: dict) -> None:
    """Fill missing PNG provenance; never re-encode already complete exports."""
    from PIL import Image, PngImagePlugin
    expected = {str(key): str(value) for key, value in (metadata or {}).items() if value is not None}
    with Image.open(path) as original:
        if all(original.info.get(key) == value for key, value in expected.items()):
            return
        pnginfo = PngImagePlugin.PngInfo()
        existing = {key: value for key, value in original.info.items() if isinstance(value, str)}
        for key, value in {**existing, **expected}.items():
            pnginfo.add_text(key, value)
        save_kwargs = {'pnginfo': pnginfo}
        if 'dpi' in original.info:
            save_kwargs['dpi'] = original.info['dpi']
        image = original.copy()
    try:
        image.save(path, **save_kwargs)
    finally:
        image.close()


class Figure:
    def _is_numbered_ax(self, name: str) -> bool:
        """Return True iff name matches ax<NUMBER>, e.g. ax1, ax2, ax10."""
        return is_numbered_ax(name)

    def _ensure_numbered_rect_axes(self, ax_name: str, kwgs: dict):
        """Create/configure a numbered rectangular axes (ax1, ax2, ...) using layout helpers."""
        return ensure_numbered_rect_axes(self, ax_name, kwgs)

    def _ensure_rect_axes(self, ax_name: str, kwgs: dict):
        """Create/configure a side rectangular axes (``axr`` / ``axl`` / ``axb``)."""
        return ensure_rect_axes(self, ax_name, kwgs)
    def _has_manual_ticks(self, ax_key: str, which: str) -> bool:
        """Return True if YAML provides manual tick positions for given axis."""
        return has_manual_ticks(self.frame, ax_key, which)

    def _axc_is_horizontal(self) -> bool:
        return axc_is_horizontal(self.frame)

    def _axc_color_config(self) -> dict:
        """Return normalized frame.axc.color config."""
        return axc_color_config(self.frame)

    def _apply_axis_endpoints(self, ax_obj, axis_cfg: dict, which: str):
        """
        which: 'x' or 'y'
        axis_cfg: self.frame['ax'].get('xaxis', {}) / 'yaxis'
        """
        return apply_axis_endpoints(self, ax_obj, axis_cfg, which)
                
    def _apply_auto_ticks(self, ax_obj, which: str):
        """Lightweight auto-tick post-processing at finalize stage.

        Goals:
        - Never print/debug here.
        - X: rotate long labels a bit.
        - Y: if log-like scale -> keep log spacing and use compact decimals for decades in [1e-2, 1e2],
             otherwise defer to Matplotlib's LogFormatter.
             if linear scale -> use ScalarFormatter with sci notation, but never touch log formatters.
        """
        return apply_auto_ticks(ax_obj, which)
        
    def __init__(self, info: Optional[Mapping] = None):
        self.t0 = time.perf_counter()

        # internal state
        self._name: Optional[str]       = None
        self._jpstyles: Optional[dict]  = None
        self._style: Optional[dict]     = {}
        self._debug_config: dict         = {}
        self._debug_overrides: dict      = {}
        self._debug: bool               = False
        self._design: bool              = False
        self._style_family: str         = ""
        self._default_layers = []
        self._axis_headings = {}
        self._paper_ticks = False
        self.print      = False
        self.mode       = "Jarvis"
        # self._jpdatas:  Optional[list]  =   []
        self._logger    = None
        self._frame     = {}
        # Colorbar axes whose cmap the project YAML names outright.  A cmap
        # that only came from the style card is a preset the layer may
        # override; one written here is not.
        self._yaml_axc_cmaps: set = set()
        self._outinfo   = {}
        self._output_metadata = {}
        self._yaml_dir  = None  # directory of the active YAML file (used to resolve relative paths)
        self.axes       = {}
        # self._axtri     = None
        self._layers    = {}
        self._render_queue = []
        self._ctx       = None
        self._preprocessor = None
        self._setup_status = "uninitialized"
        self._setup_error = None
        # allow optional initialization from a dict
        if info:
            self.from_dict(info)

    # --- name property ---
    @property
    def name(self) -> Optional[str]:
        return self._name

    @name.setter
    def name(self, value: Optional[str]) -> None:
        """Set figure name as a string (or None)."""
        if value is None:
            self._name = None
            return
        if not isinstance(value, str):
            raise TypeError("Figure.name must be a string or None")
        self._name = value

    @property
    def config(self):   
        return getattr(self, '_plot_config', {})
    
    @config.setter
    def config(self, infos):
        self._plot_config = infos
        output = infos.get("output", {})
        self.dir = self.load_path(output.get("dir", "."), base_dir=self._yaml_dir)
        if not os.path.exists(self.dir):
            os.makedirs(self.dir)
        self.fmts = output.get("formats", ["png"])
        self.dpi = output.get("dpi", 600)
        self._output_metadata = output.get("metadata", {}) if isinstance(output.get("metadata", {}), dict) else {}

    @property
    def jpstyles(self) -> Optional[dict]: 
        return self._jpstyles 
    
    @jpstyles.setter
    def jpstyles(self, value) -> None:             
        self._jpstyles = value
        
    @property
    def logger(self):
        return self._logger 
    
    @logger.setter
    def logger(self, value):
        if value is not None: 
            self._logger = value 

    @property
    def debug(self) -> bool:
        """Master switch for the design-reference overlay."""
        return self._debug

    @debug.setter
    def debug(self, value) -> None:
        """Accept ``debug: true`` or a ``debug: {...}`` per-figure override.

        The mapping form turns the overlay on and overrides the style card's
        ``Debug`` block for this figure only. It is stored in its own slot:
        ``apply_figure_config`` assigns ``debug`` *before* ``style``, and the
        style setter overwrites ``_debug_config`` wholesale, so writing the
        override there would silently lose it.
        """
        if isinstance(value, Mapping):
            overrides = {k: v for k, v in value.items() if k != "show"}
            self._debug = bool(value.get("show", True))
            self._debug_overrides = deepcopy(overrides)
            return
        self._debug = bool(value)
        self._debug_overrides = {}

    @property
    def design(self) -> bool:
        """Master switch for the column-grid underlay (``jplot --design``)."""
        return self._design

    @design.setter
    def design(self, value) -> None:
        self._design = bool(value)

    @property
    def debug_config(self) -> dict:
        """Style-card ``Debug`` block with this figure's YAML override applied."""
        from .debug_config import deep_update

        if not self._debug_overrides:
            return self._debug_config
        return deep_update(self._debug_config, self._debug_overrides)

    @property
    def frame(self):
        return self._frame 
    
    @frame.setter
    def frame(self, value) -> None: 
        if isinstance(value, Mapping) and "axlogo" in value and not isinstance(value["axlogo"], Mapping):
            raise ValueError("frame.axlogo must be a settings mapping; use --print to hide the logo")
        from ..font_runtime import prepare_font_overrides, prepare_frame_fonts
        if getattr(self, '_font_card', None) is not None:
            value = prepare_frame_fonts(self._frame, value, self._font_card)
        prepare_font_overrides(self._frame, value)
        self._legend_disabled_axes = getattr(self, "_legend_disabled_axes", set())
        for name, node in (value or {}).items():
            if isinstance(node, dict) and "legend" in node:
                declared = node["legend"]
                if declared is False or (isinstance(declared, dict) and declared.get("enabled") is False):
                    self._legend_disabled_axes.add(name)
                else:
                    self._legend_disabled_axes.discard(name)
        if self._frame is None:
            self._frame = value
        else:
            # Legend order/roles are replacement lists, not deepmerge's
            # default append lists. Explicit YAML also enables a disabled card
            # default, unless enabled:false was supplied by the user.
            value = deepcopy(value)
            legends = {}
            for name, node in (value or {}).items():
                if isinstance(node, dict) and "legend" in node:
                    legends[name] = merge_axes_legend(
                        self._frame.get(name, {}).get("legend", False), node.pop("legend")
                    )
            for _name, _node in (value or {}).items():
                _color = _node.get("color") if isinstance(_node, dict) else None
                if isinstance(_color, dict) and "cmap" in _color:
                    self._yaml_axc_cmaps.add(str(_name))
            # A list written in the YAML is the list the figure gets: appending
            # it to the card's (deepmerge's default) turns `rect: [x, y, w, h]`
            # into eight numbers and a tick list into the card's ticks plus
            # its own.
            from deepmerge import Merger
            frame_merger = Merger(
                [(list, ["override"]), (dict, ["merge"]), (set, ["union"])],
                ["override"],
                ["override"],
            )
            self._frame = frame_merger.merge(self._frame, value)
            for name, legend in legends.items():
                self._frame.setdefault(name, {})["legend"] = legend

    @property
    def yaml_colorbar_cmaps(self) -> set:
        """Colorbar axes whose cmap came from the YAML rather than the card."""
        return self._yaml_axc_cmaps
            
    @property
    def style(self) -> Optional[dict]: 
        return self._style 
    
    
    @style.setter
    def style(self, value) -> None:
        value = normalize_style_tokens(value)
        if not isinstance(value, list) or len(value) not in (1, 2):
            raise TypeError(
                "style must name a card family or [family, variant], e.g. "
                "a4paper_2x1 or [a4paper_2x1, rect]; got {!r}".format(value)
            )
        family, selected, bundle = resolve_style_bundle_payload(
            self.jpstyles, value, orientation=getattr(self, "_publication_orientation", None)
        )
        self._style_family = family
        self._paper_ticks = family.startswith("a4paper_") or family == "publication_2x1"
        from ..web_style import (WEB_FAMILIES, WEB_RIGHT_AXIS, apply_web_appearance, apply_web_fonts,
                                 apply_web_preset, apply_web_preset_appearance, size_web_card)

        if family in WEB_FAMILIES:
            apply_web_preset(bundle, getattr(self, '_web_preset', None))
            size_web_card(bundle, getattr(self, '_web_grid', 'legacy'),
                          right_axis=getattr(self, '_web_right', False),
                          panel_layout=getattr(self, '_web_panel_layout', None))
        self._frame = deepcopy(bundle["Frame"])
        self._legend_disabled_axes = set()
        self._yaml_axc_cmaps = set()
        self._style = deepcopy(bundle["Style"])
        self._geometry = bundle.get('Geometry', {})
        if family in WEB_FAMILIES:
            apply_web_appearance(self._frame, self._geometry)
            apply_web_preset_appearance(self._frame, self._style, self._geometry)
            apply_web_fonts(self._frame, self._geometry['font_families'])
            if getattr(self, '_web_right', False):
                self._frame[WEB_RIGHT_AXIS] = {
                    key: deepcopy(self._frame['ax'][key]) for key in ('labels', 'ticks')
                }
        from ..fonts import load_font_card
        from ..font_runtime import apply_font_defaults
        self._font_card = load_font_card()
        apply_font_defaults(self._frame, self._style, self._font_card)
        self._debug_config = deepcopy(bundle.get("Debug", {}))
        self._default_layers = deepcopy(bundle.get("Layers", []))
        if self.logger:
            self.logger.debug("Style: [{} : {}] used for figure -> {}".format(family, selected, self.name))
    
    @property
    def context(self):
        return self._ctx

    @context.setter
    def context(self, value):
        self._ctx = value  # 期望是 DataContext

    @property
    def preprocessor(self):
        return self._preprocessor

    @preprocessor.setter
    def preprocessor(self, value):
        self._preprocessor = value


    
    
    @property
    def layers(self): 
        return self._layers 
    
    @layers.setter
    def layers(self, infos):
        self._render_queue = []
        for layer in infos: 
            info = {}
            ax_name = layer.get('axes')
            try:
                ax = self.axes[ax_name]
            except KeyError:
                # A bare KeyError here surfaces as the axes name and nothing
                # else, which reads as a corrupt config rather than the one
                # thing that is actually wrong.
                available = ", ".join(sorted(self.axes)) or "<none>"
                raise KeyError(
                    "layer '{}' asks for axes '{}', which this style card does "
                    "not provide. This card has: {}. Run `jplot cap styles` to "
                    "see the axes each card offers.".format(
                        layer.get("name", ""), ax_name, available
                    )
                ) from None
            info['name'] = layer.get("name", "")
            info['data'] = None
            info['data_loaded'] = False
            info['layer_spec'] = layer
            info['source_refs'] = self._source_refs_from_layer(layer)
            info['share_name'] = layer.get("share_data")
            info['combine'] = layer.get("combine", "concat")
            info['coor'] = layer.get("coordinates", {})
            if "method" not in layer:
                self.logger.warning(
                    "layer '{}' has no method; drawing it as scatter".format(info['name'])
                )
            info['method'] = layer.get("method", "scatter")
            info['style'] = layer.get("style", {})
            info['colorbar'] = layer.get("colorbar", "axc")
            ax.layers.append(info)
            self._render_queue.append((ax, info))
            self.logger.debug("Successfully loaded layer -> {}".format(info["name"]))

    @staticmethod
    def _is_polars_frame(obj) -> bool:
        if pl is None:
            return False
        return isinstance(obj, (pl.DataFrame, pl.LazyFrame))

    def _polars_to_pandas(self, data, reason: str = "render"):
        if pl is None:
            return data
        if isinstance(data, (pl.LazyFrame, pl.DataFrame)):
            return polars_to_pandas(data, logger=self.logger, stage=f"figure:{reason}")
        return data

    def _source_refs_from_layer(self, layer) -> list[str]:
        refs: list[str] = []
        entries = layer.get("data", [])
        if not isinstance(entries, list):
            return refs
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            source = entry.get("source")
            if isinstance(source, str):
                refs.append(source)
            elif isinstance(source, (list, tuple)):
                refs.extend(str(item) for item in source if isinstance(item, str))
        return refs

    def _ensure_pandas_data(self, data, reason: str = "render"):
        if pl is None:
            return data
        if isinstance(data, (pl.LazyFrame, pl.DataFrame)):
            return self._polars_to_pandas(data, reason=reason)
        if isinstance(data, dict):
            return {kk: self._ensure_pandas_data(vv, reason=reason) for kk, vv in data.items()}
        return data

    def _concat_loaded_data(self, items, layer_name: str = ""):
        if len(items) == 0:
            return None
        if len(items) == 1:
            return items[0]
        if pl is not None and all(self._is_polars_frame(item) for item in items):
            lazy_items = [item if isinstance(item, pl.LazyFrame) else item.lazy() for item in items]
            return pl.concat(lazy_items, how="vertical_relaxed")
        pandas_items = [self._ensure_pandas_data(item, reason="concat-layer") for item in items]
        try:
            return pd.concat(pandas_items, ignore_index=False)
        except Exception as exc:
            # Keep drawing what can be drawn, but never drop data silently.
            if self.logger:
                shapes = ", ".join(
                    str(getattr(item, "shape", type(item).__name__)) for item in pandas_items
                )
                self.logger.warning(
                    "Layer '{}': the {} data blocks could not be concatenated, so only "
                    "the first block is drawn and the other {} are dropped.\n"
                    "\t reason \t-> {}: {}\n"
                    "\t blocks \t-> {}\n"
                    "\t hint \t\t-> blocks combined with `combine: concat` must be tables "
                    "with compatible columns (no duplicated column names); use "
                    "`combine: separate` to draw them independently.".format(
                        layer_name or "<unnamed>",
                        len(pandas_items),
                        len(pandas_items) - 1,
                        type(exc).__name__,
                        exc,
                        shapes,
                    )
                )
            return pandas_items[0]

    def _store_share_data_if_needed(self, layer, data, cache_ref: str | None = None):
        share_name = layer.get("share_data")
        if not share_name or data is None or self.context is None:
            return

        registered = False
        if self.preprocessor is not None:
            try:
                self.preprocessor.persist_named_layer(share_name, layer, data, cache_ref=cache_ref)
                registered = bool(self.preprocessor.register_named_layer(share_name, layer))
            except Exception as e:
                self.logger.debug(f"persist share_data cache failed: {e}")

        if self.context.remaining_uses(share_name) <= 0:
            return
        if not registered:
            self.context.update(share_name, data)

    @property    
    def axlogo(self):
        return self.axes['axlogo']
    
    @axlogo.setter
    def axlogo(self, kwgs):
        if "axlogo" not in self.axes.keys():
            axtp = self.fig.add_axes(**kwgs)
            axtp.set_zorder(200)
            axtp.patch.set_alpha(0) 
            
            self.axes['axlogo'] = axtp
            self.axes['axlogo'].needs_finalize = False
            self.axes['axlogo'].status = 'finalized'

        self.axlogo.layers  = []
        # Every card writes `clip: false`.  The badge is a mark, not data: its
        # axes is sized to the icon, so a clip can only ever shave a pixel row
        # off an edge, and the wordmark is written at x = 1.0 in axes
        # coordinates -- outside the axes, so unclipped is the only way it
        # exists at all.  Read from the card rather than fixed here so the
        # rule stays visible where the rest of the badge is described.
        logo_clip = bool(self.frame['axlogo'].get("clip", True))
        jhlogo = self.load_path(self.frame['axlogo']['file'])
        from PIL import Image
        with Image.open(jhlogo) as image:
            arr = np.asarray(image.convert("RGBA"))
            image_height, image_width = arr.shape[:2]

            # Logo cards historically used a 1024x1024 coordinate system.
            # Keep the image axes tied to the actual source dimensions so a
            # replacement icon (for example a 58x58 PNG) is not rendered as
            # a tiny patch in the lower-left corner.
            self.axlogo.imshow(
                arr,
                extent=(0.0, float(image_width), float(image_height), 0.0),
                origin="upper",
                # Preserve the source pixels.  Matplotlib's default
                # ``auto`` interpolation downsamples this small icon to the
                # output DPI; the PDF backend then embeds a blurry 30x30
                # image instead of the original icon.
                interpolation="none",
                clip_on=logo_clip,
            )
            self.axlogo.set_xlim(0.0, float(image_width))
            self.axlogo.set_ylim(float(image_height), 0.0)
            if self.frame['axlogo'].get("text"):
                # Cards write the wordmark to the *right* of the icon, which is
                # where it belongs while the badge sits in the bottom-left
                # corner.  A card that puts the badge in the other corner (the
                # diamond one does: the corner beside its names is occupied)
                # sets `anchor: right`, and the same entries are mirrored about
                # the icon rather than restated.
                mirror = str(self.frame['axlogo'].get("anchor", "left")).lower() == "right"
                for txt in self.frame['axlogo']['text']:
                    if mirror:
                        txt = dict(txt)
                        txt["x"] = 1.0 - float(txt.get("x", 1.0))
                        txt["ha"] = {"left": "right", "right": "left"}.get(
                            str(txt.get("ha", "left")), txt.get("ha", "left")
                        )
                        # The padding that lines the two lines up is on the
                        # side the text runs from, so it changes sides too.
                        text = str(txt.get("s", ""))
                        if text != text.lstrip(" "):
                            txt["s"] = text.strip(" ") + " " * (len(text) - len(text.lstrip(" ")))
                    self.axlogo.text(
                        **{"clip_on": logo_clip, **txt},
                        transform=self.axlogo.transAxes,
                    )
            # else: 
                # self.axlogo.text(1., 0., "Jarvis-HEP", ha="left", va='bottom', color="black", fontfamily="Fira code", fontsize="x-small", fontstyle="normal", fontweight="bold", transform=self.axlogo.transAxes)
                # self.axlogo.text(1., 0.9, "  Powered by", ha="left", va='top', color="black", fontfamily="Fira code", fontsize="xx-small", fontstyle="normal", fontweight="normal", transform=self.axlogo.transAxes)

    @property
    def axtri(self):
        return self.axes['axtri']
    
    @axtri.setter
    def axtri(self, kwgs):
        if "axtri" not in self.axes.keys():
            facecolor = kwgs.pop("facecolor", None)
            raw_ax = self.fig.add_axes(**kwgs) 
            # Booking Ternary Plot Clip_path 
            from matplotlib.path import Path
            vertices = [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0), (0.0, 0.0)]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
            raw_ax._clip_path = Path(vertices, codes)
            self._install_tri_auto_clip(raw_ax)

            # Keep rect axes patch transparent; ternary background is handled by adapter.
            raw_ax.patch.set_alpha(0)

            adapter = TernaryAxesAdapter(
                raw_ax,
                defaults={"facecolor": facecolor} if facecolor is not None else None,
                clip_path=Path(vertices, codes)  # 用 path 做 clip，transform 使用 ax.transData 已在适配器里处理
            )
            adapter._type = 'tri'
            adapter.layers = []
            adapter.status = 'configured'
            self.axes["axtri"] = adapter
        
        if "publication" in (getattr(self, "_geometry", None) or {}):
            from .publication.render import triangle

            triangle(self, self.axtri.ax)
            return
        self.axtri.plot(
            x=[0.5, 1.0, 0.5, 0.0, 0.5], 
            y=[0.0, 0.0, 1.0, 0.0, 0.0],
            **self.frame['axtri']['frame'])

        arr = np.arange(0., 1.0, self.frame['axtri']['grid']['sep'])  
        seps = np.empty(len(arr) * 2 - 1)
        seps[0::2] = arr
        seps[1::2] = np.nan
        
        x0 = seps 
        x1 = 0.5 * seps 
        x2 = 0.5 + 0.5 * seps
        x3 = 1.0 - 0.5 * seps 
                
        y0 = 0.0 * seps 
        y1 = seps 
        y2 = 1 - seps
        
        # Major ticks 
        arrt = np.arange(0., 1.0001, self.frame['axtri']['ticks']['majorsep'])
        sept = np.empty(len(arrt) * 2 - 1)
        sept[0::2] = arrt
        sept[1::2] = np.nan 
        matl = self.frame['axtri']['ticks']['majorlength']
        
        txb0 = sept 
        txb1 = sept - 0.5 * matl 
        tyb0 = 0.0 * sept 
        tyb1 = 0.0 * sept  - matl 
        
        txl0 = 0.5 * sept 
        txl1 = 0.5 * sept - 0.5 * matl 
        tyl0 = sept 
        tyl1 = sept + matl 
        
        txr0 = 1.0 - 0.5 * sept 
        txr1 = 1.0 - 0.5 * sept + matl
        tyr0 = sept 
        tyr1 = sept

        
        # Minor ticks
        arrm = np.arange(0., 1.0001, self.frame['axtri']['ticks']['minorsep'])
        sepm = np.empty(len(arrm) * 2 - 1)
        sepm[0::2] = arrm
        sepm[1::2] = np.nan 
        matm = self.frame['axtri']['ticks']['minorlength']
        
        mxb0 = sepm 
        mxb1 = sepm - 0.5 * matm 
        myb0 = 0.0 * sepm 
        myb1 = 0.0 * sepm  - matm 
        
        mxl0 = 0.5 * sepm 
        mxl1 = 0.5 * sepm - 0.5 * matm 
        myl0 = sepm 
        myl1 = sepm + matm 
        
        mxr0 = 1.0 - 0.5 * sepm 
        mxr1 = 1.0 - 0.5 * sepm + matm
        myr0 = sepm 
        myr1 = sepm
        
        ticklabels = [f"{v*100:.0f}%" for v in arrt]
        # Ticks label positions 
        lbx  = arrt - 0.7 * matl
        lby  = 0.0 * arrt - 1.4 * matl 
        
        llx  = (1.0 - arrt) / 2.0 - 1.5 * matl
        lly  = 1 - arrt + 2.0 * matl 
        
        lrx  = 1.0 - arrt / 2.0 + 1.3 * matl 
        lry  = arrt
        
        # Bottom Axis 
        gridbx = np.array([val for pair in zip(x0, x1) for val in pair]) 
        gridby = np.array([val for pair in zip(y0, y1) for val in pair]) 
        tickbx = np.array([val for pair in zip(txb0, txb1) for val in pair]) 
        tickby = np.array([val for pair in zip(tyb0, tyb1) for val in pair]) 
        minorbx = np.array([val for pair in zip(mxb0, mxb1) for val in pair]) 
        minorby = np.array([val for pair in zip(myb0, myb1) for val in pair]) 

        # Left Axis 
        gridlx = np.array([val for pair in zip(x0, x2) for val in pair])
        gridly = np.array([val for pair in zip(y0, y2) for val in pair])
        ticklx = np.array([val for pair in zip(txl0, txl1) for val in pair]) 
        tickly = np.array([val for pair in zip(tyl0, tyl1) for val in pair]) 
        minorlx = np.array([val for pair in zip(mxl0, mxl1) for val in pair]) 
        minorly = np.array([val for pair in zip(myl0, myl1) for val in pair]) 

        # Right Axis 
        gridrx = np.array([val for pair in zip(x1, x3) for val in pair])
        gridry = np.array([val for pair in zip(y1, y1) for val in pair])
        tickrx = np.array([val for pair in zip(txr0, txr1) for val in pair]) 
        tickry = np.array([val for pair in zip(tyr0, tyr1) for val in pair]) 
        minorrx = np.array([val for pair in zip(mxr0, mxr1) for val in pair]) 
        minorry = np.array([val for pair in zip(myr0, myr1) for val in pair]) 

        # Grids // Major Ticks // Minor Ticks // Tick Lables 
        # Bottom Axis 

        self.axtri.plot(x=gridbx, y=gridby, **self.frame['axtri']['grid']['style'])
        self.axtri.plot(x=tickbx, y=tickby, **self.frame['axtri']['ticks']['majorstyle'])
        self.axtri.plot(x=minorbx, y=minorby, **self.frame['axtri']['ticks']['minorstyle'])
        self.axtri.text(s=self.frame['axtri']['labels']['bottom'], **self.frame['axtri']['labels']['bottomstyle'])
        for x, y, label in zip(lbx, lby, ticklabels):
            self.axtri.text(x, y, label, **self.frame['axtri']['ticks']['bottomticklables'])

        # Right Axis 
        self.axtri.plot(x=gridrx, y=gridry, **self.frame['axtri']['grid']['style'])
        self.axtri.plot(x=tickrx, y=tickry, **self.frame['axtri']['ticks']['majorstyle'])
        self.axtri.plot(x=minorrx, y=minorry, **self.frame['axtri']['ticks']['minorstyle'])
        self.axtri.text(s=self.frame['axtri']['labels']['right'], **self.frame['axtri']['labels']['rightstyle'])
        for x, y, label in zip(lrx, lry, ticklabels):
            self.axtri.text(x, y, label, **self.frame['axtri']['ticks']['rightticklables'])

        # Left Axis 
        self.axtri.plot(x=gridlx, y=gridly, **self.frame['axtri']['grid']['style'])
        self.axtri.plot(x=ticklx, y=tickly, **self.frame['axtri']['ticks']['majorstyle'])
        self.axtri.plot(x=minorlx, y=minorly, **self.frame['axtri']['ticks']['minorstyle'])
        self.axtri.text(s=self.frame['axtri']['labels']['left'], **self.frame['axtri']['labels']['leftstyle'])
        for x, y, label in zip(llx, lly, ticklabels):
            self.axtri.text(x, y, label, **self.frame['axtri']['ticks']['leftticklables'])

        if self.debug:
            from .design_runtime import draw_ternary_reference

            draw_ternary_reference(
                self, ((lbx, lby), (lrx, lry), (llx, lly))
            )
       
    @property
    def axc(self):
        return self.axes['axc']
    
    @axc.setter
    def axc(self, kwgs):
        if "axc" not in self.axes.keys():
            # Creation: initialise axes and empty _cb state
            self._init_axc_axes("axc", kwgs)

    # ------------------------------------------------------------------
    # Named colorbar axes support  (axc2, axc_mass, axc_logL, …)
    # ------------------------------------------------------------------

    def _init_axc_axes(self, name: str, kwgs: dict) -> None:
        """Create a named colorbar axes and attach an empty _cb state dict."""
        if name in self.axes:
            return
        axc_obj = self.fig.add_axes(**kwgs)
        axc_obj._cb = {
            "mode":   "auto",
            "levels": None,
            "vmin":   None,
            "vmax":   None,
            "norm":   None,
            "cmap":   None,
            "used":   False,
        }
        self.axes[name] = axc_obj
        # Apply the card's tick/label contract immediately.  Design-reference
        # figures can intentionally have no coloured layers, so waiting for
        # colorbar finalization would leave this visible axes at Matplotlib's
        # default (left-side labels for a raw vertical axes).
        self._apply_axc_tick_config(name, axc_obj)
        if self.logger:
            self.logger.debug(f"Created named colorbar axes -> {name}")

    def _apply_axc_tick_config(self, name: str, axc_obj) -> None:
        """Apply the merged JSON tick and label configuration to an axc axis."""
        cb_frame = self.frame.get(name, {})
        is_h = axc_is_horizontal(self.frame, name)
        ticks_cfg = cb_frame.get("ticks", {}) if isinstance(cb_frame, dict) else {}
        if not isinstance(ticks_cfg, dict):
            ticks_cfg = {}

        if not is_h:
            _tp = _resolve_colorbar_tick_position(ticks_cfg, "right")
            axc_obj.yaxis.set_ticks_position(_tp)
            if _tp in {"left", "right"}:
                axc_obj.yaxis.set_label_position(_tp)
            axc_obj.tick_params(**ticks_cfg.get("both", {}))
            axc_obj.tick_params(**ticks_cfg.get("major", {}))
            axc_obj.tick_params(**ticks_cfg.get("minor", {}))
            # Re-assert the JSON-selected side after all style tick_params;
            # this prevents a broad ``both`` config from moving labels back
            # to the opposite side of a vertical colorbar.
            if _tp == "left":
                axc_obj.tick_params(
                    axis="y", which="both",
                    left=True, right=False, labelleft=True, labelright=False,
                )
            elif _tp == "right":
                axc_obj.tick_params(
                    axis="y", which="both",
                    left=False, right=True, labelleft=False, labelright=True,
                )
            elif _tp == "both":
                axc_obj.tick_params(axis="y", which="both", left=True, right=True)
            elif _tp == "none":
                axc_obj.tick_params(
                    axis="y", which="both",
                    left=False, right=False, labelleft=False, labelright=False,
                )
            label_cfg = cb_frame.get("label", {}) if isinstance(cb_frame, dict) else {}
            if not isinstance(label_cfg, dict):
                label_cfg = {}
            if label_cfg:
                label_kwargs = dict(label_cfg)
                label_text = label_kwargs.pop("ylabel", "")
                axc_obj.set_ylabel(label_text if label_text is not None else "", **label_kwargs)
            ylabel_coords = cb_frame.get("ylabel_coords") if isinstance(cb_frame, dict) else None
            if ylabel_coords:
                axc_obj.yaxis.set_label_coords(ylabel_coords["x"], ylabel_coords["y"])
            self._apply_manual_ticks(axc_obj, "y", ticks_cfg.get("y", {}))
        else:
            _tp = _resolve_colorbar_tick_position(ticks_cfg, "top", horizontal=True)
            axc_obj.xaxis.set_ticks_position(_tp)
            if _tp in {"top", "bottom"}:
                axc_obj.xaxis.set_label_position(_tp)
            axc_obj.tick_params(**ticks_cfg.get("both", {}))
            axc_obj.tick_params(**ticks_cfg.get("major", {}))
            axc_obj.tick_params(**ticks_cfg.get("minor", {}))
            if _tp == "top":
                axc_obj.tick_params(
                    axis="x", which="both",
                    top=True, bottom=False, labeltop=True, labelbottom=False,
                )
            elif _tp == "bottom":
                axc_obj.tick_params(
                    axis="x", which="both",
                    top=False, bottom=True, labeltop=False, labelbottom=True,
                )
            elif _tp == "both":
                axc_obj.tick_params(axis="x", which="both", top=True, bottom=True)
            elif _tp == "none":
                axc_obj.tick_params(
                    axis="x", which="both",
                    top=False, bottom=False, labeltop=False, labelbottom=False,
                )
            label_cfg = cb_frame.get("label", {}) if isinstance(cb_frame, dict) else {}
            if not isinstance(label_cfg, dict):
                label_cfg = {}
            if cb_frame.get("isxlabel") and label_cfg:
                label_kwargs = dict(label_cfg)
                label_text = label_kwargs.pop("xlabel", "")
                axc_obj.set_xlabel(label_text if label_text is not None else "", **label_kwargs)
            self._apply_manual_ticks(axc_obj, "x", ticks_cfg.get("x", {}))

        apply_tick_zorder(axc_obj, ticks_cfg)
        self._apply_axc_offset_text(axc_obj, is_h, cb_frame, ticks_cfg)

    def _apply_axc_offset_text(self, axc_obj, is_h: bool, cb_frame, ticks_cfg: dict) -> None:
        """Keep the colorbar's ``x10^n`` offset text in scale with its tick labels.

        ``tick_params(labelsize=...)`` never reaches ``axis.offsetText``, so a 4pt
        colorbar would otherwise carry the 10pt rcParams default next to its
        numbers.  The JSON ``offset_text`` block is splatted last and wins over
        the inherited size; ``show: false`` drops the exponent entirely, for
        cards that fold it into the label instead.
        """
        axis = axc_obj.xaxis if is_h else axc_obj.yaxis
        cfg = cb_frame.get("offset_text") if isinstance(cb_frame, dict) else None
        cfg = dict(cfg) if isinstance(cfg, dict) else {}
        if cfg.pop("show", True) is False:
            axis.offsetText.set_visible(False)
            return
        # A colorbar's exponent carries as much meaning as its numbers but is
        # read once, so it is sized a notch above the ticks rather than level
        # with them -- at 4-5pt, matching exactly is legible only under a loupe.
        scale = float(cfg.pop("scale", 1.25))
        if not {"fontsize", "size"} & set(cfg):
            # ``major`` overrides ``both`` in tick_params, so read it first.
            for block in ("major", "both"):
                sub = ticks_cfg.get(block)
                if isinstance(sub, dict) and sub.get("labelsize") is not None:
                    cfg["fontsize"] = float(sub["labelsize"]) * scale
                    break
        # Matplotlib hangs a vertical colorbar's exponent off the *right* edge
        # (x=1, ha="right"), so it grows leftwards into whatever sits beside the
        # bar -- on the rect cards, the main axes.  Anchor it to the bar's left
        # edge instead and close the 3pt gap, so it rides on top of the bar.
        pad = cfg.pop("pad", None if is_h else 0.0)
        if pad is not None:
            axis.OFFSETTEXTPAD = float(pad)
        if not is_h:
            if "x" not in cfg:
                cfg["x"] = 0.0
            if not {"ha", "horizontalalignment"} & set(cfg):
                cfg["ha"] = "left"
            if not {"va", "verticalalignment"} & set(cfg):
                cfg["va"] = "bottom"
        if cfg:
            axis.offsetText.set(**cfg)

    def _finalize_axc(self, name: str) -> None:
        """Draw the colorbar for a named axc* axes using its pre-built _cb state."""
        axc_obj = self.axes.get(name)
        if axc_obj is None or not hasattr(axc_obj, "_cb"):
            return
        if not axc_obj._cb.get("used"):
            return

        is_h = axc_is_horizontal(self.frame, name)

        mappable = axc_obj._cb.get('mappable')
        if mappable is None:
            mappable = mpl.cm.ScalarMappable(
                cmap=axc_obj._cb.get("cmap") or mpl.rcParams.get("image.cmap", "rainbow"),
                norm=axc_obj._cb.get("norm"),
            )
            mappable.set_array([])

        color_options = {}
        if "publication" in (getattr(self, "_geometry", None) or {}):
            color_options["extend"] = self.frame[name]["extend"]
        if not is_h:
            cbar = self.fig.colorbar(mappable, cax=axc_obj, **color_options)
            cbar.minorticks_on()
            if axc_obj._cb.get("vmin") is not None and axc_obj._cb.get("vmax") is not None:
                axc_obj.set_ylim(axc_obj._cb["vmin"], axc_obj._cb["vmax"])
            if str(axc_obj._cb.get("mode", "auto")).lower() == "log":
                from matplotlib.ticker import LogLocator
                axc_obj.yaxis.set_minor_locator(LogLocator(subs="auto"))
            else:
                from matplotlib.ticker import AutoMinorLocator
                axc_obj.yaxis.set_minor_locator(AutoMinorLocator())
            self._apply_axc_tick_config(name, axc_obj)
        else:
            cbar = self.fig.colorbar(mappable, cax=axc_obj, orientation="horizontal", **color_options)
            cbar.minorticks_on()
            if axc_obj._cb.get("vmin") is not None and axc_obj._cb.get("vmax") is not None:
                axc_obj.set_xlim(axc_obj._cb["vmin"], axc_obj._cb["vmax"])
            if str(axc_obj._cb.get("mode", "auto")).lower() == "log":
                from matplotlib.ticker import LogLocator
                axc_obj.xaxis.set_minor_locator(LogLocator(subs="auto"))
            else:
                from matplotlib.ticker import AutoMinorLocator
                axc_obj.xaxis.set_minor_locator(AutoMinorLocator())
            self._apply_axc_tick_config(name, axc_obj)

        if "publication" in (getattr(self, "_geometry", None) or {}):
            outline = self.frame[name]["outline"]
            cbar.outline.set_edgecolor(outline["color"])
            cbar.outline.set_linewidth(outline["width"])
        if self.logger:
            self.logger.debug(f"Finalized colorbar axes -> {name}")
        if getattr(self, '_web_rect', False):
            cbar.outline.set_edgecolor(self._geometry['appearance']['baseline'])
            cbar.outline.set_linewidth(0.6)

    # ------------------------------------------------------------------
    # Colorbar pre-scan (called at the start of render())
    # ------------------------------------------------------------------

    def _prescan_colorbar_ranges(self) -> None:
        """Pre-scan all coloured layers to build _cb for every axc* axes.

        For each colorbar axis that has at least one bound layer:
        1. Load the layer data (DataPreprocessor cache makes this cheap).
        2. Collect the colour-channel data range.
        3. Release the data immediately (memory profile unchanged).
        4. Resolve vmin/vmax from frame config + data ranges, validate,
           and build the norm object via precompute_colorbar_cb().

        After this call all _cb dicts are fully populated and treated as
        read-only during the main render loop.
        """
        cb_ranges: dict[str, list] = {}
        cb_style_cmaps: dict[str, object] = {}

        for ax, ly in self._render_queue:
            cb_name = ly.get("colorbar", "axc")
            if cb_name not in self.axes:
                continue

            coor = ly.get("coor", {})
            style = dict(ly.get("style") or {})
            method_key = str(ly.get("method", "scatter")).lower()
            is_separate = str(ly.get("combine", "concat")).strip().lower() in {
                "separate",
                "seperate",
            }
            block_options = (
                separate_block_options(ly.get("layer_spec") or {}) if is_separate else {}
            )
            candidate_styles = [style]
            candidate_styles.extend(
                {**style, **dict(option.get("style") or {})}
                for option in block_options.values()
            )

            if not any(layer_uses_color(item, coor, method_key) for item in candidate_styles):
                continue

            for candidate_style in candidate_styles:
                if candidate_style.get("cmap") is not None and layer_cmap_wins(
                    self, cb_name, axc_color_config(self.frame, cb_name)
                ):
                    cb_style_cmaps.setdefault(cb_name, candidate_style.get("cmap"))
                    break

            # Load data for color range only — do not append health observations
            # (render loop will load again and observe once).
            runtime_load_layer_runtime_data(self, ly, observe=False)
            df = ly.get("data")
            if df is not None:
                df = self._ensure_pandas_data(df, reason="prescan:colorbar")
                color_cfg = axc_color_config(self.frame, cb_name)
                blocks = df.items() if isinstance(df, dict) else ((None, df),)
                for block_key, block_df in blocks:
                    block_style = dict(style)
                    if block_key is not None:
                        block_style.update(
                            (block_options.get(block_key) or {}).get("style") or {}
                        )
                    if not layer_uses_color(block_style, coor, method_key):
                        continue
                    lo, hi = collect_layer_color_range(
                        block_df,
                        coor,
                        block_style,
                        scale=color_cfg.get("scale"),
                        method_key=method_key,
                        literal_grid=getattr(self, '_web_rect', False),
                    )
                    if lo is not None or hi is not None:
                        cb_ranges.setdefault(cb_name, []).append((lo, hi))
            # Release immediately to preserve memory profile
            runtime_release_layer_runtime_data(self, ly, consume_sources=False)

        # Build _cb for each colorbar that has data
        for cb_name, ranges in cb_ranges.items():
            axc_obj = self.axes.get(cb_name)
            if axc_obj is None or not hasattr(axc_obj, "_cb"):
                continue
            color_cfg = axc_color_config(self.frame, cb_name)
            if cb_name in cb_style_cmaps and layer_cmap_wins(self, cb_name, color_cfg):
                color_cfg["cmap"] = cb_style_cmaps[cb_name]
            axc_obj._cb.update(
                precompute_colorbar_cb(color_cfg, ranges, logger=self.logger,
                                       expand_flat=getattr(self, '_web_rect', False))
            )




    @property
    def axcorr(self):
        return self.axes[CORR_AXES]

    @axcorr.setter
    def axcorr(self, kwgs):
        ensure_corr_axes(self, kwgs)

    @property
    def ax(self): 
        return self.axes['ax']

    @ax.setter
    def ax(self, kwgs):
        if "ax" not in self.axes.keys():
            raw_ax = self.fig.add_axes(**kwgs)
            if "facecolor" in kwgs.keys():
                raw_ax.set_facecolor(kwgs['facecolor'])
            adapter = StdAxesAdapter(raw_ax)
            adapter._type = "rect"
            adapter.layers = []
            self.axes['ax'] = adapter 
            adapter.status = 'configured'
        
        if self.frame['ax'].get("spines"): 
            if "color" in self.frame['ax']['spines']:
                for s in self.axes['ax'].spines.values():
                    s.set_color(self.frame['ax']['spines']['color'])
             
        def _safe_cast(v):
            try:
                return float(v)
            except Exception:
                return v
                    
        xlim = self.frame["ax"].get("xlim")
        if xlim:
            xlim = list(map(_safe_cast, xlim))
            self.ax.set_xlim(xlim)

        ylim = self.frame["ax"].get("ylim")
        if ylim:
            ylim = list(map(_safe_cast, ylim))
            self.ax.set_ylim(ylim)

                    
        from matplotlib.ticker import AutoMinorLocator
        if self.frame['ax'].get("yscale", "").lower() == 'log':
            self.ax.set_yscale("log")
            from matplotlib.ticker import LogLocator
            self.ax.yaxis.set_minor_locator(LogLocator(subs='auto'))
            hide_log_minor_tick_labels(self.ax, "y")
        else:
            self.ax.yaxis.set_minor_locator(AutoMinorLocator())
        
        if self.frame['ax'].get("xscale", "").lower() == 'log':
            self.ax.set_xscale("log")
            from matplotlib.ticker import LogLocator
            self.ax.xaxis.set_minor_locator(LogLocator(subs='auto'))
            hide_log_minor_tick_labels(self.ax, "x")
        else:
            self.ax.xaxis.set_minor_locator(AutoMinorLocator())
        


        if self.frame["ax"].get("text"): 
            for txt in self.frame["ax"]["text"]:
                if txt.get("transform", False):
                    txt.pop("transform")
                    self.ax.text(**txt, transform=self.ax.transAxes)
                else:
                    self.ax.text(**txt)

        self._layout_title = apply_axis_title(self, self.ax, "ax")



        if self.frame['ax']['labels'].get("x"):
            self.ax.set_xlabel(self.frame['ax']['labels']['x'], **self.frame['ax']['labels']['xlabel'])
        if self.frame['ax']['labels'].get("y"):
            self.ax.set_ylabel(self.frame['ax']['labels']['y'], **self.frame['ax']['labels']['ylabel'])
            if not getattr(self, '_web_layout', False):
                self.ax.yaxis.set_label_coords(self.frame['ax']['labels']['ylabel_coords']['x'], self.frame['ax']['labels']['ylabel_coords']['y'])

        if self.frame['ax']['labels'].get("zorder"):
            for spine in self.ax.spines.values():
                spine.set_zorder(self.frame['ax']['labels']['zorder'])

        # Apply manual ticks here at initialization if provided in YAML
        ax_ticks_cfg = self.frame.get('ax', {}).get('ticks', {})
        self._apply_manual_ticks(self.ax, "x", ax_ticks_cfg.get('x', {}))
        self._apply_manual_ticks(self.ax, "y", ax_ticks_cfg.get('y', {}))


        self.ax.tick_params(**self.frame['ax']['ticks'].get("both", {}))
        self.ax.tick_params(**self.frame['ax']['ticks'].get("major", {}))
        self.ax.tick_params(**self.frame['ax']['ticks'].get("minor", {}))

        # After the tick_params trio: it rewrites every label from the axis'
        # stored parameters, so a rotation applied earlier is reset to zero.
        apply_tick_label_props(self, self.ax, "x", ax_ticks_cfg.get('x', {}))
        apply_tick_label_props(self, self.ax, "y", ax_ticks_cfg.get('y', {}))
        
        apply_tick_zorder(self.ax, ax_ticks_cfg)
        apply_grid(self, self.axes['ax'], 'ax')

        self._apply_axis_endpoints(self.axes['ax'], self.frame['ax'].get('xaxis', {}), "x")
        self._apply_axis_endpoints(self.axes['ax'], self.frame['ax'].get('yaxis', {}), "y")

        # ---- Finalize logic with auto-ticks injection ----
        if getattr(self.ax, 'needs_finalize', True) and hasattr(self.ax, 'finalize'):
            orig_finalize = self.ax.finalize
            def wrapped_finalize():
                # try:
                #     if not self._has_manual_ticks('ax', 'x'):
                #         self._apply_auto_ticks(self.ax, 'x')
                #     if not self._has_manual_ticks('ax', 'y'):
                #         self._apply_auto_ticks(self.ax, 'y')
                # except Exception as e:
                #     if self.logger:
                #         self.logger.warning(f"Auto ticks failed on ax: {e}")
                try:
                    orig_finalize()
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Finalize failed on axes 'ax': {e}")
            self.ax.finalize = wrapped_finalize
            self.ax.finalize()

        self.logger.debug("Loaded main rectangle axes -> ax")

    def _apply_legend_on_axes(self, ax_name: str, ax_obj, leg_cfg: dict):
        """Apply frame.<axes>.legend after all real layer handles are available."""
        right_legend = ax_name == 'ax' and 'right_legend' in (getattr(self, '_geometry', None) or {})
        if right_legend and isinstance(leg_cfg, dict):
            leg_cfg = {key: value for key, value in leg_cfg.items()
                       if key not in ('bbox_to_anchor', 'ncol', 'mode', 'title')}
            leg_cfg.update(loc='upper left', ncols=1, alignment='left', borderaxespad=0, borderpad=0, frameon=False)
        target_ax = ax_obj.ax if hasattr(ax_obj, "ax") else ax_obj
        layer_specs = getattr(self, "_legend_layers", {}).get(ax_name, [])
        return apply_legend(
            target_ax, leg_cfg, getattr(self, "_legend_layer_handles", {}).get(ax_name, {}),
            base_dir=self._yaml_dir, layer_specs=layer_specs,
            capture_bindings=right_legend and getattr(self, '_web_marks', None) is not None,
        )


    def _install_tri_auto_clip(self, ax):
        """
        Install auto-clip wrappers on this Axes so that any newly created or
        added artists are clipped to ax._clip_path (data coords) automatically.
        This affects high-level draw calls (plot/scatter/contour/contourf/imshow)
        and low-level add_* entry points (add_line/add_collection/add_patch/add_artist).
        """
        if not hasattr(ax, "_jp_orig"):
            ax._jp_orig = {}

        def _wrap_high_level(name):
            if hasattr(ax, name) and name not in ax._jp_orig:
                ax._jp_orig[name] = getattr(ax, name)
                def wrapped(self_ax, *args, **kwargs):
                    out = ax._jp_orig[name](*args, **kwargs)
                    # Only auto-clip if a triangular clip path is defined
                    if getattr(self_ax, "_clip_path", None) is not None:
                        auto_clip(out, self_ax)
                    return out
                setattr(ax, name, MethodType(wrapped, ax))

        # Wrap common high-level APIs
        for m in ("plot", "scatter", "contour", "contourf", "imshow"):
            _wrap_high_level(m)

        # Wrap low-level add_* so indirect additions are also clipped
        def _wrap_add(name):
            if hasattr(ax, name) and name not in ax._jp_orig:
                ax._jp_orig[name] = getattr(ax, name)
                def wrapped_add(self_ax, artist, *args, **kwargs):
                    if getattr(self_ax, "_clip_path", None) is not None:
                        try:
                            artist.set_clip_path(self_ax._clip_path, transform=self_ax.transData)
                        except Exception:
                            pass
                    return ax._jp_orig[name](artist, *args, **kwargs)
                setattr(ax, name, MethodType(wrapped_add, ax))

        for m in ("add_line", "add_collection", "add_patch", "add_artist"):
            _wrap_add(m)

    def savefig(self):
        interaction = getattr(self, '_interaction_payload', None)
        fixed_canvas = "publication" in (getattr(self, "_geometry", None) or {}) or interaction is not None or 'width_px' in (getattr(self, '_geometry', None) or {})
        log = self.logger
        if log is None:
            from loguru import logger as log
        # Keep raster glyph advances consistent with the unhinted print outlines.
        settings = {'text.hinting': 'none'}
        if fixed_canvas:
            settings['savefig.bbox'] = None
        with mpl.rc_context(settings):
            for fmt in self.fmts:
                spf = os.path.join(self.dir, "{}.{}".format(self.name, fmt))
                metadata = _savefig_metadata(fmt, self._output_metadata)
                if getattr(self, '_web_preset', None):
                    metadata['Title'] = self._output_metadata.get('Title') or self.frame['ax'].get('title') or self.name
                try:
                    self.fig.savefig(spf, dpi=self.dpi, metadata=metadata)
                except (TypeError, ValueError) as exc:
                    message = str(exc).lower()
                    unsupported = ('metadata not supported' in message or
                                   ('unexpected keyword argument' in message and "'metadata'" in message))
                    if not unsupported:
                        raise
                    log.warning(f'{fmt} backend does not support metadata; saving without provenance: {exc}')
                    self.fig.savefig(spf, dpi=self.dpi)
                if str(fmt).lower().lstrip(".") == "png":
                    _write_png_metadata(spf, metadata)
                if str(fmt).lower().lstrip('.') == 'svg' and getattr(self, '_web_preset', None):
                    from .web_preset_runtime import css_svg_canvas

                    css_svg_canvas(spf, self.fig)
                if str(fmt).lower().lstrip(".") == 'svg' and interaction is not None and getattr(self, '_web_rect', False):
                    from .web_interaction import add_svg_targets

                    add_svg_targets(spf, interaction)
                log.info(f'Saved {self.name!r} -> {spf}')
        if interaction is not None and self.fmts:
            from .interaction import write_interaction

            write_interaction(os.path.join(self.dir, f'{self.name}.interaction.json'), interaction)

    def load_axes(self):
        for ax, kws in self.frame['axes'].items():
            try:
                self.logger.debug("Loading axes -> {}".format(ax))
            except Exception:
                pass

            if ax == "axlogo":
                self.axlogo = kws
            elif ax == "axtri":
                self.axtri  = kws
            elif ax == CORR_AXES:
                # Before the axc* branch on purpose: 'axcorr' also starts with
                # 'axc', and the colorbar branch would swallow the panel.
                self.axcorr = kws
            elif ax == "axc":
                self.axc    = kws
            elif ax.startswith("axc") and len(ax) > 3:
                # named secondary colorbar axes: axc2, axc_mass, axc_logL, …
                self._init_axc_axes(ax, kws)
            elif ax == "ax":
                self.ax     = kws
            elif ax in SIDE_AXES:
                self._ensure_rect_axes(ax, kws)
            elif self._is_numbered_ax(ax):
                self._ensure_numbered_rect_axes(ax, kws)
            else:
                allowed = ", ".join(f"'{n}'" for n in SIDE_AXES)
                try:
                    self.logger.warning(
                        f"Unsupported axes key '{ax}'. Only 'ax', {allowed}, "
                        "or 'ax<NUMBER>' are allowed."
                    )
                except Exception:
                    pass
        
        # import matplotlib.pyplot as plt
        # plt.show()
    
    def plot(self):
        self.render()
        # for layer in self.layers:
        if self.design:
            from .design_grid import draw_design_grid

            draw_design_grid(self)
        if self.debug:
            draw_design_reference(self)
        if self.design or self.debug:
            from .ink import align_figure_text

            align_figure_text(self.fig)
        self.savefig()
        import matplotlib.pyplot as plt
        plt.close(self.fig)
        
    def render(self):
        from ..font_runtime import pin_figure_fonts, rc_font_settings
        from .ink import align_figure_text
        card = getattr(self, '_font_card', None)
        settings = rc_font_settings(card) if card is not None else {}
        with mpl.rc_context({**settings, 'text.hinting': 'none'}):
            self._render()
            publication = "publication" in (getattr(self, "_geometry", None) or {})
            if publication:
                from .publication.render import decorate, validate

                decorate(self)
            if card is not None:
                self.fig._jarvis_axes = self.axes
                pin_figure_fonts(self.fig, self.frame, card)
            align_figure_text(self.fig)
            if getattr(self, '_web_rect', False):
                from .web_rect_runtime import finalize_web_rect

                finalize_web_rect(self)
                align_figure_text(self.fig)
            elif publication:
                validate(self)
            elif getattr(self, "_pie_input", None) is None:
                fit_axis_headings(self)

    def _render(self):
        """
        Render all layers attached to each axes (we appended them in axtri/axlogo setters).
        """
        if getattr(self, '_pie_input', None) is not None:
            from .pie_runtime import render_pie

            render_pie(self, self._pie_input)
            return
        memtrace_checkpoint(
            self.logger,
            "figure.render.before",
            None,
            extra={
                "figure": self.name,
                "layers": len(self._render_queue),
            },
        )

        # Pre-scan: collect colour ranges and build _cb for all axc* axes
        # before any layer is rendered.  This makes colorbar limits fully
        # determined by frame config + data — never by render order.
        self._prescan_colorbar_ranges()

        self._legend_layer_handles = {}
        self._legend_layers = {}
        axes_names = {id(ax): name for name, ax in self.axes.items()}
        for ax, ly in self._render_queue:
            runtime_load_layer_runtime_data(self, ly)
            try:
                rendered = runtime_render_layer(self, ax, ly)
                name = axes_names[id(ax)]
                if getattr(self, '_web_right', False):
                    from ..web_style import WEB_RIGHT_AXIS
                    from .web_rect_runtime import overlay_right_layer

                    if name == WEB_RIGHT_AXIS:
                        overlay_right_layer(self.ax.ax, rendered)
                    name = 'ax'
                specs = self._legend_layers.setdefault(name, [])
                self._legend_layer_handles.setdefault(name, {})[f"@layer:{len(specs)}"] = rendered
                specs.append(ly.get("layer_spec", {}))
            finally:
                runtime_release_layer_runtime_data(self, ly)

        for ax_name, ax in self.axes.items():
            # mark drawn after all layers on this axes
            if hasattr(ax, 'status'):
                ax.status = 'drawn'

        for name, ax in self.axes.items():
            try:
                legend_config = self.frame.get(name, {}).get("legend", False)
                legend_config = effective_axes_legend(
                    legend_config, self._legend_layers.get(name, []),
                    explicitly_disabled=name in getattr(self, "_legend_disabled_axes", set()),
                )
                self._apply_legend_on_axes(name, ax, legend_config)
            except Exception as e:
                raise ValueError(f"Legend draw failed on axes '{name}': {e}") from e

        # Finalize all colorbar axes (axc and any named axc*)
        for name in list(self.axes.keys()):
            if is_colorbar_ax(name):
                try:
                    self._finalize_axc(name)
                except Exception as e:
                    if "publication" in (getattr(self, "_geometry", None) or {}):
                        raise
                    if self.logger:
                        self.logger.warning(f"Colorbar finalize failed on '{name}': {e}")

        # ---- Finalize axes that want it ----
        for name, ax in self.axes.items():
            if self._paper_ticks:
                if is_colorbar_ax(name):
                    direction = 'x' if axc_is_horizontal(self.frame, name) else 'y'
                    apply_paper_major_ticks(ax.xaxis if direction == 'x' else ax.yaxis)
                elif name == 'ax' or is_rect_ax(name):
                    apply_paper_major_ticks(ax.xaxis)
                    apply_paper_major_ticks(ax.yaxis)
            # Auto ticks only if user did not provide manual ticks for this axis
            if name in {'ax', 'axr'}:
                if not self._has_manual_ticks(name, 'x'):
                    self._apply_auto_ticks(ax, 'x')
                if not self._has_manual_ticks(name, 'y'):
                    self._apply_auto_ticks(ax, 'y')
            elif is_colorbar_ax(name):
                axc_tick_axis = 'x' if axc_is_horizontal(self.frame, name) else 'y'
                if not self._has_manual_ticks(name, axc_tick_axis):
                    self._apply_auto_ticks(self.axes[name], axc_tick_axis)
                continue  # already handled above, skip finalize below
            if getattr(ax, 'needs_finalize', True) and hasattr(ax, 'finalize'):
                try:
                    ax.finalize()
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Finalize failed on axes '{name}': {e}")
        memtrace_checkpoint(
            self.logger,
            "figure.render.after",
            None,
            extra={
                "figure": self.name,
                "axes": len(self.axes),
            },
        )

    def _apply_manual_ticks(self, ax_obj, which: str, ticks_cfg: dict):
        """Apply manual ticks if YAML provides them; otherwise keep auto.
        YAML:
          frame.ax.ticks.x: { positions: [...], labels: [...] }
          frame.ax.ticks.y: { positions: [...], labels: [...] }
          frame.axc.ticks.y: { positions: [...], labels: [...] }
        """
        return apply_manual_ticks(self, ax_obj, which, ticks_cfg)
            
    def from_dict(self, info: Mapping) -> bool:
        """Apply settings from a dict. Returns True on successful setup."""
        return apply_figure_config(self, info)
    
    def load_path(self, path, base_dir=None):
        """Resolve a path string.

        Rules:
          - "&JP/..." is resolved relative to the Jarvis-PLOT repository root.
          - Absolute paths are kept.
          - Relative paths are resolved relative to `base_dir` if provided, otherwise CWD.
        """
        return str(resolve_project_path(path, base_dir=base_dir or self._yaml_dir or "."))
    

    def _eval_series(self, df: pd.DataFrame, set: dict):
        """
        Evaluate an expression/column name against df safely.
        - If expr is a direct column name, returns that series.
        - If expr is a python expression, eval with df columns in scope.
        """
        try: 
            self.logger.debug("Loading variable expression -> {}".format(set['expr'])) 
        except Exception:
            pass 
        if not "expr" in set.keys():
            raise ValueError(f"expr need for axes {set}.")
        arr = eval_dataframe_expression(
            df,
            set["expr"],
            logger=self.logger,
            fillna=set.get("fillna", None),
        )
        return np.asarray(arr)





    # def auto_clip(artists, ax, clip_obj=None, transform=None):
def auto_clip(artists, ax):
        
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import Patch as MplPatch
    from matplotlib.container import BarContainer, ErrorbarContainer
    
    def _apply_to_one(a):
        try:
            a.set_clip_path(ax._clip_path, transform=ax.transData)
            return True
        except Exception:
            return False
        
    def _apply(obj):
        if _apply_to_one(obj):
            return True
        coll = getattr(obj, "collections", None)
        if coll is not None:
            for c in coll:
                _apply_to_one(c)
            return True
        if isinstance(obj, BarContainer):
            for p in obj.patches:
                _apply_to_one(p)
            return True
        if isinstance(obj, ErrorbarContainer):
            for line in obj.lines:
                _apply_to_one(line)
            if hasattr(obj, "has_xerr") and obj.has_xerr and obj.has_yerr:
                for lc in getattr(obj, "barlinecols", []):
                    _apply_to_one(lc)
            return True
        # 4) violinplot 
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, (list, tuple)):
                    for a in v:
                        _apply_to_one(a)
                else:
                    _apply_to_one(v)
            return True
        # 5) iterabile object 
        try:
            iterator = iter(obj)
        except TypeError:
            return False
        else:
            for a in iterator:
                _apply_to_one(a)
            return True

    _apply(artists)
    return artists
