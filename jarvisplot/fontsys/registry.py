"""Jarvis-managed font library under ``$JARVIS_HOME/fonts``.

Reads do not create directories. Writes replace the registry atomically.
Operating-system fonts are never modified.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

class FontDataError(ValueError):
    """User-supplied font data cannot be read. The font CLI exits 2."""

    def __init__(self, message: str, *, diagnostics: list | None = None, hint: str | None = None):
        super().__init__(message)
        self.diagnostics = list(diagnostics or [])
        self.hint = hint


_REGISTERED: set[str] = set()
_ADDED_PATHS: set[str] = set()
_BOUND_HOME: str | None = None
_LIBRARY = threading.RLock()
_REG_KEY: tuple | None = None
_REG_DATA: dict | None = None


def library_lock():
    """Serialize managed-library reads and writes inside one process.

    ``FileLock`` is held by the process. Threads in that process need this
    lock as well, or two installs can publish torn registry rows.
    """
    return _LIBRARY


_HOME_CACHE: tuple[tuple, Path] | None = None


def jarvis_home() -> Path:
    """Resolve ``JARVIS_HOME`` once per environment value.

    A changed ``JARVIS_HOME``, or a changed home directory when the variable
    is unset, resolves again. Repeated reads in one render do not.
    """
    global _HOME_CACHE
    configured = os.environ.get("JARVIS_HOME")
    if configured:
        raw = Path(configured).expanduser()
        key = ("env", str(raw.absolute()))
    else:
        key = ("home", str(Path.home()))
        raw = Path.home() / ".jarvis"
    if _HOME_CACHE is not None and _HOME_CACHE[0] == key:
        return _HOME_CACHE[1]
    resolved = raw.resolve()
    _HOME_CACHE = (key, resolved)
    return resolved


def fonts_root() -> Path:
    return jarvis_home() / "fonts"


def registry_path() -> Path:
    return fonts_root() / "registry.json"


def files_root() -> Path:
    return fonts_root() / "files"


def _empty() -> dict:
    return {"schema_version": 1, "faces": []}


def _registry_error(path: Path, detail: str) -> FontDataError:
    """Reject a registry without rewriting it."""
    hint = (
        "The damaged registry was not modified. Restore the previous registry.json, "
        "or point JARVIS_HOME at a new directory and run `jplot fonts install`."
    )
    message = f"Invalid font registry {path}: {detail}"
    return FontDataError(f"{message} {hint}", hint=hint, diagnostics=[{
        "code": "FONT_REGISTRY_INVALID",
        "message": message,
        "source": str(path),
        "hint": hint,
    }])


def _validate_registry(data, path: Path) -> dict:
    """Return a copy of a schema-1 registry, or raise ``FontDataError``."""
    if not isinstance(data, dict):
        raise _registry_error(path, "the root must be a JSON object.")
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise _registry_error(path, f"schema_version must be 1, not {version!r}.")
    faces = data.get("faces")
    if not isinstance(faces, list):
        raise _registry_error(path, "faces must be an array.")
    seen: set[str] = set()
    slots: dict[str, str] = {}
    cleaned = []
    for index, item in enumerate(faces):
        where = f"faces[{index}]"
        if not isinstance(item, dict):
            raise _registry_error(path, f"{where} must be an object.")
        for field in ("id", "sha256", "stored", "family", "weight", "collection_index"):
            if field not in item:
                raise _registry_error(path, f"{where} is missing {field}.")
        face_id = item["id"]
        digest = item["sha256"]
        stored = item["stored"]
        family = item["family"]
        weight = item["weight"]
        collection_index = item["collection_index"]
        if not isinstance(face_id, str) or not face_id:
            raise _registry_error(path, f"{where}.id must be a non-empty string.")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise _registry_error(path, f"{where}.sha256 must be 64 lowercase hex characters.")
        if not isinstance(stored, str) or not stored:
            raise _registry_error(path, f"{where}.stored must be a relative path.")
        relative = Path(stored)
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or chr(0) in stored or not (files_root() / relative).resolve().is_relative_to(files_root().resolve())):
            raise _registry_error(path, f"{where}.stored is not a safe relative path.")
        if not isinstance(family, str) or not family.strip():
            raise _registry_error(path, f"{where}.family must be a non-empty string.")
        for field in ("filename", "ps_name", "style_name", "version"):
            if item.get(field) is not None and not isinstance(item[field], str):
                raise _registry_error(path, f"{where}.{field} must be a string.")
        names = item.get("original_filenames", [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise _registry_error(path, f"{where}.original_filenames must be an array of strings.")
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise _registry_error(path, f"{where}.weight must be an integer.")
        if isinstance(collection_index, bool) or not isinstance(collection_index, int) or collection_index < 0:
            raise _registry_error(path, f"{where}.collection_index must be an integer >= 0.")
        expected = f"sha256:{digest}:{collection_index}"
        if face_id != expected:
            raise _registry_error(path, f"{where}.id does not match its sha256 and collection_index.")
        if face_id in seen:
            raise _registry_error(path, f"duplicate face id {face_id}.")
        seen.add(face_id)
        if "style" in item and item["style"] is not None and not isinstance(item["style"], str):
            raise _registry_error(path, f"{where}.style must be a string.")
        slot = str(relative)
        previous = slots.get(slot)
        if previous is not None and previous != digest:
            raise _registry_error(
                path, f"inconsistent digests for {stored} face {collection_index}."
            )
        slots[slot] = digest
        cleaned.append(dict(item))
    return {"schema_version": 1, "faces": cleaned}


def _invalidate_registry_cache() -> None:
    global _REG_KEY, _REG_DATA
    _REG_KEY = None
    _REG_DATA = None


def read_registry() -> dict:
    """Return the registry. A repeated read of an unchanged file does not parse it again."""
    from .stats import record

    with _LIBRARY:
        path = registry_path()
        if not path.is_file():
            return _empty()
        try:
            stat = path.stat()
        except OSError as exc:
            raise _registry_error(path, f"cannot read the file ({exc}).") from exc
        key = (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        global _REG_KEY, _REG_DATA
        if _REG_KEY == key and _REG_DATA is not None:
            record("cache_hits")
            return {
                "schema_version": 1,
                "faces": [dict(item) for item in _REG_DATA["faces"]],
            }
        record("registry_read_count")
        record("cache_misses")
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise _registry_error(path, f"the file is not UTF-8 ({exc}).") from exc
        except json.JSONDecodeError as exc:
            raise _registry_error(path, f"the file is not valid JSON ({exc}).") from exc
        except OSError as exc:
            raise _registry_error(path, f"cannot read the file ({exc}).") from exc
        try:
            validated = _validate_registry(data, path)
        except FontDataError:
            _REG_KEY = None
            _REG_DATA = None
            raise
        _REG_KEY = key
        _REG_DATA = validated
        return {
            "schema_version": 1,
            "faces": [dict(item) for item in validated["faces"]],
        }


def write_registry(data: dict) -> None:
    from ..cache_registry import FileLock, _write_json

    path = registry_path()
    with FileLock(path.with_suffix(".lock")):
        _write_json(path, data)


def is_managed(path: Path) -> bool:
    try:
        Path(path).resolve().relative_to(files_root())
    except ValueError:
        return False
    return True


def stored_path(record: dict) -> Path:
    relative = Path(record["stored"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Registry face {record.get('id')} has an unsafe path")
    return files_root() / relative


def classify_source(path: Path) -> str:
    path = Path(path).resolve()
    if is_managed(path):
        return "managed"
    try:
        import matplotlib

        bundled = Path(matplotlib.get_data_path()) / "fonts"
        path.relative_to(bundled.resolve())
        return "bundled"
    except Exception:
        return "system"


def find_face(face_id: str) -> dict | None:
    for record in read_registry()["faces"]:
        if record.get("id") == face_id:
            return record
    return None


def match_managed(family: str, weight, style: str) -> dict | None:
    """Managed face whose family, weight, and style match. Near weights are not faces."""
    from .policy import normalize_style, weight_value

    try:
        target = weight_value(weight)
    except Exception:
        return None
    wanted = family.casefold()
    requested = normalize_style(style)
    for record in read_registry()["faces"]:
        if str(record.get("family", "")).casefold() != wanted:
            continue
        if normalize_style(record.get("style") or "normal") != requested:
            continue
        if int(record.get("weight", 400)) != target:
            continue
        path = stored_path(record)
        if not path.is_file():
            continue
        return {**record, "path": str(path)}
    return None


def publish(records: list[dict]) -> dict:
    """Add faces whose ids are new. Existing identical ids keep one stored file."""
    from ..cache_registry import FileLock, _write_json

    path = registry_path()
    with _LIBRARY, FileLock(path.with_suffix(".lock")):
        current = read_registry()
        known = {item["id"]: item for item in current["faces"]}
        added = []
        for record in records:
            current_row = known.get(record["id"])
            if current_row is not None:
                names = list(current_row.get("original_filenames") or [])
                extra = list(record.get("original_filenames") or [])
                filename = record.get("filename")
                if filename and filename != current_row.get("filename"):
                    extra.append(filename)
                for name in extra:
                    if name and name not in names and name != current_row.get("filename"):
                        names.append(name)
                if names != list(current_row.get("original_filenames") or []):
                    current_row["original_filenames"] = names
                continue
            current["faces"].append(record)
            known[record["id"]] = record
            added.append(record["id"])
        current["schema_version"] = 1
        _write_json(path, current)
        _invalidate_registry_cache()
    return {"added": added, "faces": current["faces"]}


def drop_face(face_id: str) -> dict:
    """Remove one registry row and return it. The caller deletes the file."""
    from ..cache_registry import FileLock, _write_json

    path = registry_path()
    with _LIBRARY, FileLock(path.with_suffix(".lock")):
        current = read_registry()
        kept = []
        removed = None
        for record in current["faces"]:
            if record.get("id") == face_id and removed is None:
                removed = record
                continue
            kept.append(record)
        if removed is None:
            raise ValueError(
                f"No managed font face {face_id}. Run `jplot fonts list --source managed` to see face ids."
            )
        current["faces"] = kept
        _write_json(path, current)
        _invalidate_registry_cache()
    return removed


def clear_registration() -> None:
    _REGISTERED.clear()
    _ADDED_PATHS.clear()


def added_font_paths() -> set[str]:
    """Standalone faces Matplotlib was given. Inventory does not list them twice."""
    return set(_ADDED_PATHS)


def registered_collection_index(source: Path, weight, style: str) -> int | None:
    """The registered index of a managed collection for this weight and style.

    ``None`` means the file is not a managed collection, or no registered face
    has that weight and style. Callers must not then search the other indexes.
    """
    source = Path(source)
    if not is_managed(source):
        return None
    from .policy import normalize_style, weight_value

    try:
        target = weight_value(weight)
    except Exception:
        return None
    requested = normalize_style(style)
    resolved = source.resolve()
    for record in read_registry()["faces"]:
        try:
            path = stored_path(record).resolve()
        except ValueError:
            continue
        if path != resolved:
            continue
        if int(record.get("weight", 400)) != target:
            continue
        if normalize_style(record.get("style") or "normal") != requested:
            continue
        return int(record.get("collection_index") or 0)
    return None


def index_is_registered(source: Path, index: int) -> bool:
    if not is_managed(source):
        return True
    resolved = Path(source).resolve()
    for record in read_registry()["faces"]:
        try:
            path = stored_path(record).resolve()
        except ValueError:
            continue
        if path == resolved and int(record.get("collection_index") or 0) == int(index):
            return True
    return False


_FIND_FONT = None


def _install_findfont_wrapper() -> None:
    """Point Matplotlib's module findfont at the current manager.

    The wrapper is installed once, and only over Matplotlib's own function.
    A test that hides a family replaces ``findfont`` and must keep that
    replacement when a new JARVIS_HOME rebuilds the manager.
    """
    global _FIND_FONT
    from matplotlib import font_manager

    if _FIND_FONT is None:
        def _live_findfont(*args, **kwargs):
            return font_manager.fontManager.findfont(*args, **kwargs)

        _live_findfont._jarvis_live = True
        _FIND_FONT = _live_findfont
    current = font_manager.findfont
    if current is _FIND_FONT or getattr(current, "_jarvis_live", False):
        return
    if str(getattr(current, "__module__", "")).startswith("matplotlib"):
        font_manager.findfont = _FIND_FONT


def _rebuild_font_manager() -> None:
    from matplotlib import font_manager

    font_manager.fontManager = font_manager.FontManager()
    _install_findfont_wrapper()


def register_managed() -> list[str]:
    """Add managed files from the current JARVIS_HOME. Never writes the cache.

    A different JARVIS_HOME drops the previous process font list first, so a
    managed face from another library cannot be selected by family name.
    """
    global _BOUND_HOME
    home = str(jarvis_home())
    if _BOUND_HOME != home:
        if _BOUND_HOME is not None:
            from .epoch import bump_font_epoch

            bump_font_epoch()
            _rebuild_font_manager()
            _REGISTERED.clear()
        _BOUND_HOME = home
    from .faces import extract_face

    data = read_registry()
    pending = []
    for record in data["faces"]:
        face = record.get("id")
        if not face or face in _REGISTERED:
            continue
        try:
            path = stored_path(record)
        except ValueError:
            continue
        if not path.is_file():
            continue
        try:
            usable = extract_face(path, int(record.get("collection_index") or 0))
        except (OSError, ValueError):
            continue
        pending.append((face, usable))
    if not pending:
        return []
    from matplotlib import font_manager

    added = []
    for face, usable in pending:
        font_manager.fontManager.addfont(usable)
        _REGISTERED.add(face)
        _ADDED_PATHS.add(str(Path(usable).resolve()))
        added.append(usable)
    return added


def invalidate_caches(*, library: bool = True) -> None:
    """Drop process font caches after a configuration or library change.

    ``library=False`` is an alias or card edit. The installed files did not
    change, so Matplotlib's font list is left in place. Installing or removing
    a face passes ``library=True`` and rebuilds that list. Scientific and
    expression caches are left alone. File-identity caches stay valid until
    the file stat changes.
    """
    from .epoch import bump_font_epoch

    bump_font_epoch()
    from ..forest_text import font_path

    font_path.cache_clear()
    from ..forest_text import _text_metrics_mm_cached
    from .adapters import clear_compatibility_cache
    from .resolver import clear_resolution_cache
    import sys

    _text_metrics_mm_cached.cache_clear()
    # Keep a CLI-only edit lightweight when no plotting backend is loaded.
    ink = sys.modules.get("jarvisplot.Figure.ink")
    if ink is not None and hasattr(ink, "_outline"):
        ink._outline.cache_clear()
    clear_compatibility_cache()
    clear_resolution_cache()
    if not library:
        return
    _rebuild_font_manager()
    global _BOUND_HOME
    _BOUND_HOME = str(jarvis_home())
    clear_registration()
    _invalidate_registry_cache()
    register_managed()
