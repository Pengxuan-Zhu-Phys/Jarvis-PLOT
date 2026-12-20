#!/usr/bin/env python3
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Tuple


PREFERRED_STYLE_VARIANTS = ("rect", "Ternary", "rect_5x1", "dynesty_runplot", "rectcmap", "TernaryCmap")


def apply_paper_major_ticks(axis):
    """Use round linear steps and aim for four to six visible major ticks."""
    from matplotlib.ticker import AutoLocator

    locator = axis.get_major_locator()
    if axis.get_scale() == "linear" and isinstance(locator, AutoLocator):
        # Five intervals allow six labels when both endpoints are ticks.
        # Matplotlib counts the ticks inside the view for min_n_ticks.
        # Single-digit step multiples keep labels short on narrow paper panels.
        locator.set_params(nbins=5, min_n_ticks=4, steps=[1, 2, 3, 4, 5, 6, 8, 10])


def normalize_style_tokens(value):
    """``style: a4paper_2x1`` and ``style: [a4paper_2x1]`` name the same card.

    The schema accepts both spellings; everything downstream indexes tokens,
    and a bare string would be read one character at a time.
    """
    if isinstance(value, str):
        value = [value]
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and value[0] == 'web':
        from ..web_style import WEB_VARIANTS

        if len(value) == 1:
            return ['web1x1']
        if len(value) == 2 and value[1] in WEB_VARIANTS:
            return [f'web{value[1]}']
    return value


def lookup_style_card(jpstyles: Mapping[str, Any], value) -> Tuple[str, str, dict]:
    """Return the read-only recipe without compiling its geometry."""
    value = normalize_style_tokens(value)
    if len(value) == 2:
        family_name = value[0]
        variant_name = value[1]
        family = jpstyles[family_name]
        bundle = family[variant_name]
    elif len(value) == 1:
        family_name = value[0]
        family = jpstyles.get(family_name, {})
        variant_name = next((key for key in PREFERRED_STYLE_VARIANTS if key in family), None)
        if variant_name is None and family:
            variant_name = next(iter(family.keys()))
        if variant_name is None:
            raise KeyError(f"Style family '{family_name}' has no usable variant")
        bundle = family[variant_name]
    else:
        raise TypeError("Style tokens must contain one family or family+variant")

    return family_name, variant_name, bundle


def resolve_style_bundle_payload(jpstyles: Mapping[str, Any], value, *, orientation=None) -> Tuple[str, str, dict]:
    """Resolve style tokens to a private, mutable bundle for a single figure."""
    family_name, variant_name, bundle = lookup_style_card(jpstyles, value)
    if family_name == "publication_2x1":
        from .publication.cards import compile_card, select_card

        bundle = compile_card(select_card(variant_name, bundle, orientation))
    return family_name, variant_name, deepcopy(bundle)


def resolve_style_bundle(jpstyles: Mapping[str, Any], value) -> Tuple[str, str, dict, dict]:
    """
    Resolve a style token list into concrete Frame/Style payloads.

    Returns:
        (family_name, variant_name, frame_dict, style_dict)
    """
    family_name, variant_name, bundle = resolve_style_bundle_payload(jpstyles, value)

    return (
        family_name,
        variant_name,
        deepcopy(bundle["Frame"]),
        deepcopy(bundle["Style"]),
    )
