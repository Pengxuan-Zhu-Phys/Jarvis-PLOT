"""Persistent typography card.

The packaged card recommends families. The user file stores sparse overrides
and is never a copy of the packaged defaults. Reading a card does not scan
fonts, import Matplotlib, or create a configuration directory.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path

from .policy import HELVETICA_FALLBACKS, policy

ROLES = ("title", "axis_label", "tick", "legend", "text", "annotation", "caption")
MATH_FONTSETS = tuple(policy()["math_fontsets"])
WEIGHTS = tuple(policy()["weights"])
STYLES = tuple(policy()["styles"])
ROLE_FIELDS = ("family", "size_pt", "weight", "style")
FAMILY_KEYS_V1 = frozenset({"sans", "serif"})
FAMILY_KEYS_V2 = frozenset({"sans", "serif", "mono", "body"})
SHORT_FAMILIES = ("sans", "serif", "mono", "body")
_GROUP_ADDRESSES = frozenset({"families", "math", "roles", *(f"roles.{role}" for role in ROLES)})


class FontCardError(ValueError):
    """An invalid persisted font card."""


class FontCardUsageError(FontCardError):
    """An invalid command argument or editable address."""


def font_card_path() -> Path:
    home = Path(os.environ.get("JARVIS_HOME") or Path.home() / ".jarvis")
    return home.expanduser().resolve() / "plot-fonts.json"


def _packaged_path() -> Path:
    return Path(__file__).resolve().parent.parent / "cards" / "fonts" / "default.json"


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _address(path: str) -> list[str]:
    if path in SHORT_FAMILIES:
        return ["families", path]
    if path == "math":
        return ["math", "fontset"]
    parts = str(path).split(".")
    if (len(parts) == 2 and parts[0] == "families" and parts[1] in FAMILY_KEYS_V2
            or parts == ["math", "fontset"]
            or len(parts) == 3 and parts[0] == "roles" and parts[1] in ROLES
            and parts[2] in ROLE_FIELDS):
        return parts
    raise FontCardUsageError(
        f"Unknown editable font-card path {path!r}; use sans, serif, mono, body, math, "
        "families.sans, families.serif, families.mono, families.body, math.fontset "
        "or roles.<role>.family/size_pt/weight/style"
    )


def _validate_value(path: str, value) -> None:
    field = path.split(".")[-1]
    if field in FAMILY_KEYS_V2 or field == "family":
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise FontCardUsageError(f"{path}: expected a nonempty font family without surrounding whitespace")
    elif field == "fontset":
        if value not in MATH_FONTSETS:
            raise FontCardUsageError(f"{path}: choose {', '.join(MATH_FONTSETS)}")
    elif field == "size_pt":
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value <= 0):
            raise FontCardUsageError(f"{path}: expected a positive finite point size or null (inherit style size)")
    elif field == "weight":
        if not (isinstance(value, str) and value in WEIGHTS or
                not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and 0 <= value <= 1000):
            raise FontCardUsageError(f"{path}: expected a font weight name or a number from 0 to 1000")
    elif field == "style" and value not in STYLES:
        raise FontCardUsageError(f"{path}: choose {', '.join(STYLES)}")


def _family_fields(version: int) -> set[str]:
    if version == 1:
        return set(FAMILY_KEYS_V1)
    if version == 2:
        return set(FAMILY_KEYS_V2)
    raise FontCardError("Font card must be an object with schema_version 1 or 2")


def _validate(card: dict) -> None:
    if not isinstance(card, dict) or type(card.get("schema_version")) is not int:
        raise FontCardError("Font card must be an object with schema_version 1 or 2")
    version = card["schema_version"]
    expected = _family_fields(version)
    if set(card) != {"schema_version", "families", "math", "roles"}:
        raise FontCardError("Font card fields must be schema_version, families, math and roles")
    for key, fields in (("families", expected), ("math", {"fontset"}), ("roles", set(ROLES))):
        if not isinstance(card[key], dict) or set(card[key]) != fields:
            raise FontCardError(f"{key}: expected fields {sorted(fields)}")
    for key, value in card["families"].items():
        _validate_value(f"families.{key}", value)
    _validate_value("math.fontset", card["math"]["fontset"])
    for role, settings in card["roles"].items():
        if not isinstance(settings, dict) or set(settings) != set(ROLE_FIELDS) | {"recommended_size_pt"}:
            raise FontCardError(f"roles.{role}: invalid role fields")
        for key in ROLE_FIELDS:
            _validate_value(f"roles.{role}.{key}", settings[key])
        _validate_value(f"roles.{role}.size_pt", settings["recommended_size_pt"])


def _packaged_card() -> dict:
    card = json.loads(_packaged_path().read_text(encoding="utf-8"))
    _validate(card)
    return card


def _persisted_schema(overrides: dict) -> int:
    families = overrides.get("families") or {}
    if any(key in families for key in ("mono", "body")):
        return 2
    return 1


def _read_overrides() -> dict:
    path = font_card_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise FontCardError(f"Invalid font-card JSON in {path}: {exc}") from exc
    version = data.get("schema_version") if isinstance(data, dict) else None
    if (not isinstance(data, dict) or type(version) is not int or version not in (1, 2)
            or not isinstance(data.get("overrides"), dict)):
        raise FontCardError(f"Invalid font overrides in {path}; expected schema_version 1 or 2 and overrides object")
    if set(data) != {"schema_version", "overrides"}:
        raise FontCardError(f"Unexpected font override fields in {path}")
    overrides = data["overrides"]

    def walk(node, prefix=""):
        for key, value in node.items():
            address = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                if address not in _GROUP_ADDRESSES:
                    raise FontCardError(f"Unknown font override group {address!r}")
                walk(value, address)
            else:
                _address(address)
                _validate_value(address, value)

    try:
        walk(overrides)
    except FontCardUsageError as exc:
        raise FontCardError(f"Invalid font overrides in {path}: {exc}") from exc
    return overrides


class FontCard(dict):
    """Effective values with the sparse user intent kept separate."""


def load_font_card(recommended: bool = False) -> dict:
    card = _packaged_card()
    overrides = {}
    if not recommended:
        overrides = _read_overrides()
        card = _merge(card, overrides)
        _validate(card)
    result = FontCard(card)
    result.overrides = overrides
    return result


def _family_name(family: str) -> str:
    return "STIXGeneral" if family.casefold() in ("stix", "stixgeneral") else family


def resolve_role(role: str, card: dict | None = None) -> dict:
    if role not in ROLES:
        raise FontCardUsageError(f"Unknown font role {role!r}; choose {', '.join(ROLES)}")
    card = load_font_card() if card is None else card
    result = deepcopy(card["roles"][role])
    result["family"] = _family_name(card["families"].get(result["family"], result["family"]))
    result["math_fontfamily"] = card["math"]["fontset"]
    return result


def font_card_payload(role: str | None = None, recommended: bool = False) -> dict:
    card = load_font_card(recommended=recommended)
    families = card["families"]
    return {
        "card": card,
        "recommended": _packaged_card(),
        "roles": {name: resolve_role(name, card) for name in ([role] if role else ROLES)},
        "aliases": {
            "sans": families["sans"],
            "serif": families["serif"],
            "mono": families["mono"],
            "body": families["body"],
            "math": card["math"]["fontset"],
        },
        "source": "recommended" if recommended else "effective",
        "user_path": str(font_card_path()),
        "has_overrides": bool(_read_overrides()) if not recommended else False,
        "precedence": "explicit YAML/layer > explicit user role fields > style card > packaged font card",
        "size_policy": "null preserves the plot style size; numeric size_pt overrides it; recommended_size_pt is drafting advice",
        "missing_font_policy": (
            "Helvetica uses the first installed similar sans family; "
            "Arial uses Liberation Sans; other missing families are errors"
        ),
        "helvetica_fallbacks": list(HELVETICA_FALLBACKS),
        "math_engine": "MathText ($...$); external LaTeX font configuration is independent",
    }


def _write_overrides(target: Path, overrides: dict) -> None:
    from ..cache_registry import _write_json

    _write_json(target, {"schema_version": _persisted_schema(overrides), "overrides": overrides})


def update_font_card(path: str, value) -> dict:
    parts = _address(path)
    _validate_value(path, value)
    from ..cache_registry import FileLock

    target = font_card_path()
    with FileLock(target.with_suffix(".lock")):
        overrides = _read_overrides()
        node = overrides
        for key in parts[:-1]:
            node = node.setdefault(key, {})
        node[parts[-1]] = value
        _validate(_merge(_packaged_card(), overrides))
        _write_overrides(target, overrides)
        payload = font_card_payload()
    from .registry import invalidate_caches

    invalidate_caches(library=False)
    return payload


def reset_font_card(path: str | None = None) -> dict:
    parts = _address(path) if path is not None else None
    target = font_card_path()
    if not target.exists():
        return font_card_payload()
    from ..cache_registry import FileLock

    with FileLock(target.with_suffix(".lock")):
        if parts is None:
            target.unlink(missing_ok=True)
        else:
            overrides = _read_overrides()
            node = overrides
            parents = []
            for key in parts[:-1]:
                parents.append((node, key))
                node = node.get(key, {})
            node.pop(parts[-1], None)
            for parent, key in reversed(parents):
                if not parent.get(key):
                    parent.pop(key, None)
            if overrides:
                _write_overrides(target, overrides)
            else:
                target.unlink(missing_ok=True)
        payload = font_card_payload()
    from .registry import invalidate_caches

    invalidate_caches(library=False)
    return payload
