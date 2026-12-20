#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict


def load_cmaps(load_path: Callable[[str], str], logger=None) -> None:
    """Load and register JarvisPLOT colormaps from the internal JSON bundle."""
    try:
        from .utils import cmaps

        json_path = "&JP/jarvisplot/cards/colors/colormaps.json"
        cmap_summary = cmaps.setup(load_path(json_path), force=True)
        if logger:
            logger.debug(f"JarvisPLOT: colormaps registered: {cmap_summary}")
            try:
                logger.debug(f"JarvisPLOT: available colormaps sample: {cmaps.list_available()}")
            except Exception:
                pass
    except Exception as e:
        if logger:
            logger.warning(f"JarvisPLOT: failed to initialize colormaps: {e}")


def load_interpolators(config: Dict[str, Any], yaml_dir, shared=None, logger=None):
    """Parse YAML interpolator specs and register them for lazy use in expressions."""
    from .inner_func import clear_external_funcs

    clear_external_funcs()
    cfg = config.get("Functions", None) if isinstance(config, dict) else None
    if cfg is not None:
        from .inner_func import set_external_funcs_getter
        from .utils.interpolator import InterpolatorManager

        mgr = InterpolatorManager.from_yaml(
            cfg,
            yaml_dir=yaml_dir,
            shared=shared,
            logger=logger,
        )
        set_external_funcs_getter(lambda: (mgr.as_eval_funcs() or {}))
        if logger:
            logger.debug(f"JarvisPLOT: Functions registered: {mgr.summary()}")
        return mgr


def _requested_styles(figures):
    """Read only requested cards on render. Keep every variant for family defaults."""
    from .Figure.style_runtime import normalize_style_tokens
    from .pie_contract import has_pie_layer, pie_style_tokens

    requested = set()
    for info in figures:
        if not isinstance(info, dict) or info.get("enable") is False:
            continue
        if info.get("type") == "forest":
            from .forest_contract import STYLE

            style = info.get("style", STYLE)
        elif has_pie_layer(info):
            style = pie_style_tokens(info)
        else:
            style = info.get("style", "a4paper_2x1")
        for raw in (style, info.get("style_card")):
            tokens = normalize_style_tokens(raw)
            if isinstance(tokens, list) and tokens and all(isinstance(t, str) for t in tokens):
                requested.add(tuple(tokens))
    return requested


def load_styles(load_path: Callable[[str], str], logger=None, *, figures=None) -> Dict[str, Dict[str, Any]]:
    """Load the internal style preference and bundle files."""
    from .web_style import WEB_FAMILIES, size_web_card

    requested = _requested_styles(figures) if figures is not None else None
    spp = "&JP/jarvisplot/cards/style_preference.json"
    style: Dict[str, Dict[str, Any]] = {}
    if logger:
        logger.debug("Loading internal Format set -> {}".format(load_path(spp)))
    with open(load_path(spp), "r") as f1:
        stl = json.load(f1)
        for sty, boudle in stl.items():
            style[sty] = {}
            for kk, vv in boudle.items():
                if requested is not None and (sty,) not in requested and (sty, kk) not in requested:
                    continue
                vpath = load_path(vv)
                if vpath and os.path.exists(vpath):
                    if logger:
                        logger.debug("Loading '{}' boudle, {} Style \n\t-> {}".format(sty, kk, vpath))
                    with open(vpath, "r") as f2:
                        card = json.load(f2)
                    if sty in WEB_FAMILIES:
                        card = size_web_card(card)
                    style[sty][kk] = card
                else:
                    if logger:
                        logger.error("Style Not Found: '{}' boudle, {} Style \n\t-> {}".format(sty, kk, vpath))
    return style
