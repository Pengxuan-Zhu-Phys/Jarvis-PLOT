"""Public font API.

The implementation is split across ``jarvisplot.fontsys``. This module remains
the stable import path for cards, discovery, and resolution.
"""
from __future__ import annotations

from .fontsys.card import (
    FontCard,
    FontCardError,
    FontCardUsageError,
    MATH_FONTSETS,
    ROLE_FIELDS,
    ROLES,
    STYLES,
    WEIGHTS,
    font_card_path,
    font_card_payload,
    load_font_card,
    reset_font_card,
    resolve_role,
    update_font_card,
)
from .fontsys.inventory import font_inventory
from .fontsys.manager import FontManager
from .fontsys.model import FontRequest, ResolvedFont
from .fontsys.policy import HELVETICA_FALLBACKS
from .fontsys.decision import FontResolutionError, evaluate_resolution, require_face
from .fontsys.resolver import alias_of, match_font, resolve_font, resolve_request
from .fontsys.validator import check_fonts

__all__ = [
    "FontCard",
    "FontCardError",
    "FontCardUsageError",
    "FontManager",
    "FontRequest",
    "FontResolutionError",
    "ResolvedFont",
    "evaluate_resolution",
    "require_face",
    "HELVETICA_FALLBACKS",
    "MATH_FONTSETS",
    "ROLE_FIELDS",
    "ROLES",
    "STYLES",
    "WEIGHTS",
    "alias_of",
    "check_fonts",
    "font_card_path",
    "font_card_payload",
    "font_inventory",
    "load_font_card",
    "match_font",
    "reset_font_card",
    "resolve_font",
    "resolve_request",
    "resolve_role",
    "update_font_card",
]
