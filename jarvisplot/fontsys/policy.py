"""Versioned font policy loaded from JSON cards.

Family names and substitution chains live in the cards. Rendering code asks
this module instead of carrying its own copies.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_CARDS = Path(__file__).resolve().parent.parent / "cards" / "fonts"


class PolicyError(ValueError):
    """The packaged font policy card is missing or malformed."""


def _read(name: str) -> dict:
    path = _CARDS / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"Cannot read font policy {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"Font policy {path} must be a JSON object")
    return data


@lru_cache(maxsize=1)
def policy() -> dict:
    data = _read("policy.json")
    if data.get("schema_version") != 1 or not isinstance(data.get("fallbacks"), dict):
        raise PolicyError("cards/fonts/policy.json must be schema_version 1 with a fallbacks object")
    return data


@lru_cache(maxsize=1)
def usage() -> dict:
    data = _read("usage.json")
    aliases = data.get("aliases")
    if data.get("schema_version") != 1 or not isinstance(aliases, dict):
        raise PolicyError("cards/fonts/usage.json must be schema_version 1 with an aliases object")
    return data


def aliases() -> tuple[str, ...]:
    return tuple(policy()["aliases"])


def fallbacks_for(family: str) -> tuple[str, ...]:
    """Return the declared chain for a recommended family, or the family alone."""
    chains = policy()["fallbacks"]
    for name, chain in chains.items():
        if name.casefold() == family.casefold():
            return tuple(chain)
    return (family,)


def normalize_style(style) -> str:
    """Map a requested style onto normal, italic, or oblique."""
    text = str(style or "normal").casefold()
    if text in {"italic", "oblique", "normal"}:
        return text
    if text in {"regular", "roman", "book"}:
        return "normal"
    return text


def weight_value(weight) -> int:
    if isinstance(weight, bool):
        raise PolicyError(f"Invalid font weight {weight!r}")
    if isinstance(weight, str):
        table = policy()["weights"]
        if weight not in table:
            raise PolicyError(f"Unknown font weight {weight!r}")
        return int(table[weight])
    return int(round(float(weight)))


def math_family(fontset: str) -> str:
    mapping = policy()["math_families"]
    try:
        return mapping[fontset]
    except KeyError as exc:
        raise PolicyError(f"Unknown math fontset {fontset!r}") from exc


def sample_for(alias: str) -> str | None:
    return policy().get("samples", {}).get(alias)


def renderers_for(alias: str) -> tuple[str, ...]:
    values = usage()["aliases"].get(alias, ())
    return tuple(values)


def substitution() -> dict:
    """Default substitution policy. Nearest-weight matching is off."""
    data = policy().get("substitution") or {}
    return {
        "nearest_weight": bool(data.get("nearest_weight", False)),
        "declared_family_chain": bool(data.get("declared_family_chain", True)),
    }


def requirements_for(alias: str) -> tuple[dict, ...]:
    """Weights and styles an alias must satisfy. The regular face is not enough."""
    rows = (policy().get("requirements") or {}).get(alias)
    if not isinstance(rows, list) or not rows:
        return ({"weight": "normal", "style": "normal"},)
    return tuple(rows)


def alias_names() -> frozenset[str]:
    return frozenset(aliases())


HELVETICA_FALLBACKS = tuple(policy()["fallbacks"]["Helvetica"])
