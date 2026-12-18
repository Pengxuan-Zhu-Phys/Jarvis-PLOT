"""Font-file identity: hashes, face records, and TrueType collection indexes."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG


def sha256_file(path: Path) -> str:
    """Hash a font file. Installation checks call this directly.

    Render-time identity goes through :func:`content_id`, which reuses the
    digest while the file stat is unchanged. This function always reads.
    """
    from .stats import record_hash

    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
            size += len(chunk)
    record_hash(size)
    return digest.hexdigest()


def face_id(digest: str, index: int) -> str:
    return f"sha256:{digest}:{index}"


def _unicode_name(font, name_id: int) -> str | None:
    table = font["name"]
    for record in table.names:
        if record.nameID != name_id:
            continue
        try:
            text = record.toUnicode()
        except Exception:
            continue
        if text and text.strip():
            return text.strip()
    return None


def _face_style(font, style_name: str) -> str:
    """Distinguish italic and oblique when the font metadata does."""
    name = style_name.casefold()
    oblique = "oblique" in name
    italic = "italic" in name
    if "OS/2" in font:
        selection = int(font["OS/2"].fsSelection)
        oblique = oblique or bool(selection & 512)
        italic = italic or bool(selection & 1)
    if oblique and not italic:
        return "oblique"
    if italic or ("head" in font and bool(font["head"].macStyle & 2) and not oblique):
        return "italic"
    return "normal"


def _record(font, path: Path, digest: str, index: int) -> dict:
    family = _unicode_name(font, 16) or _unicode_name(font, 1) or path.stem
    style_name = _unicode_name(font, 17) or _unicode_name(font, 2) or "Regular"
    version = _unicode_name(font, 5)
    weight = 400
    if "OS/2" in font:
        weight = int(font["OS/2"].usWeightClass)
    return {
        "id": face_id(digest, index),
        "sha256": digest,
        "filename": path.name,
        "family": family,
        "style_name": style_name,
        "ps_name": _unicode_name(font, 6),
        "weight": weight,
        "style": _face_style(font, style_name),
        "version": version,
        "collection_index": index,
        "variable": "fvar" in font,
    }


@contextmanager
def _open_collection(path: Path):
    """Open a collection without treating known fontTools metadata quirks as warnings."""
    from fontTools.ttLib import TTCollection
    from ..forest_text import _ttc_metadata_logs

    with _ttc_metadata_logs(str(path)), TTCollection(str(path)) as collection:
        yield collection


def _remember_cmap(digest: str, index: int, font) -> None:
    try:
        cmap = font.getBestCmap() or {}
    except Exception:
        cmap = {}
    _store(_CMAP, (digest, int(index)), dict(cmap))


def describe_file(path: Path) -> list[dict]:
    """Read face records. Raise ValueError when the file is not a usable font.

    The same unchanged file is parsed once per process. The content digest
    is taken from :func:`content_id`, so a second description does not hash
    the file again.
    """
    from .stats import record

    path = Path(path)
    try:
        key = _stat_key(path)
    except OSError as exc:
        raise ValueError(f"{path.name} is not a usable TrueType or OpenType font ({exc}).") from exc
    cached = _META.get(key)
    if cached is not None:
        record("cache_hits")
        return [dict(item) for item in cached]
    record("cache_misses")
    record("metadata_parse_count")
    suffix = path.suffix.lower()
    try:
        digest = content_id(path)
        if suffix in {".ttc", ".otc"}:
            with _open_collection(path) as collection:
                records = []
                for index, font in enumerate(collection.fonts):
                    _remember_cmap(digest, index, font)
                    records.append(_record(font, path, digest, index))
        else:
            from fontTools.ttLib import TTFont

            with TTFont(str(path)) as font:
                _remember_cmap(digest, 0, font)
                records = [_record(font, path, digest, 0)]
    except Exception as exc:
        raise ValueError(
            f"{path.name} is not a usable TrueType or OpenType font ({exc}). "
            "Choose a .ttf, .otf, or .ttc file."
        ) from exc
    _store(_META, key, records)
    return [dict(item) for item in records]


def score_collection(collection, family: str, weight, style: str) -> int:
    """Pick the collection face the way forest text has always picked it."""
    from matplotlib.font_manager import weight_dict

    target = weight_dict.get(weight, weight)
    if not isinstance(target, (int, float)):
        target = 400
    requested_italic = style != "normal"
    wanted = family.casefold()
    candidates = []
    for index, face in enumerate(collection.fonts):
        names = set()
        for record in face["name"].names:
            if record.nameID not in (1, 16):
                continue
            try:
                names.add(record.toUnicode().casefold())
            except Exception:
                continue
        if wanted not in names:
            continue
        italic = bool(face["head"].macStyle & 2)
        candidates.append((italic != requested_italic, abs(face["OS/2"].usWeightClass - target), index))
    if not candidates:
        raise ValueError(f"No face in the collection matches {family!r}")
    return min(candidates)[2]


def collection_index(path: Path, family: str, weight, style: str) -> int:
    suffix = Path(path).suffix.lower()
    if suffix not in {".ttc", ".otc"}:
        return 0
    with _open_collection(Path(path)) as collection:
        return score_collection(collection, family, weight, style)


_SHA: dict[tuple, str] = {}
_META: dict[tuple, list] = {}
_CMAP: dict[tuple, dict] = {}
_EXTRACTED: dict[tuple, tuple[str, tuple]] = {}
_EXTRACT_SETTINGS = "strip-hint-v1"
_CACHE_LIMIT = 512


def file_identity(path: Path) -> tuple | None:
    """Resolved path, device, inode, size, and nanosecond mtime.

    ``None`` means the path is not a file that can be reused. Callers compare
    this tuple before trusting a cached font decision.
    """
    path = Path(path)
    try:
        stat = path.stat()
        resolved = str(path.resolve())
    except OSError:
        return None
    if not S_ISREG(stat.st_mode):
        return None
    return (
        resolved,
        int(getattr(stat, "st_dev", 0) or 0),
        int(getattr(stat, "st_ino", 0) or 0),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )


def _stat_key(path: Path) -> tuple:
    identity = file_identity(path)
    if identity is None:
        raise FileNotFoundError(path)
    return identity


def _store(cache: dict, key, value) -> None:
    if len(cache) >= _CACHE_LIMIT:
        cache.clear()
    cache[key] = value


def content_id(path: Path) -> str:
    """SHA-256 of a font file, reused while the path, size, and mtime stay the same."""
    from .stats import record

    path = Path(path)
    key = _stat_key(path)
    cached = _SHA.get(key)
    if cached is not None:
        record("cache_hits")
        return cached
    record("cache_misses")
    digest = sha256_file(path)
    _store(_SHA, key, digest)
    return digest


def extract_face(source: Path, index: int) -> str:
    """Return the standalone face for ``index`` inside an already chosen file.

    A TrueType or OpenType collection is extracted from this path. The family
    name is not used to search for another installed file. Standalone fonts
    are returned unchanged. Hint programs that crash FreeType at small sizes
    are removed from the extracted face only.
    """
    source = Path(source).resolve()
    suffix = source.suffix.lower()
    if suffix not in {".ttc", ".otc"}:
        return str(source)
    from .stats import record

    digest = content_id(source)
    key = (digest, int(index), _EXTRACT_SETTINGS)
    cached = _EXTRACTED.get(key)
    if cached and file_identity(Path(cached[0])) == cached[1]:
        record("cache_hits")
        return cached[0]
    record("collection_extraction_count")
    import tempfile

    with _open_collection(source) as collection:
        if index < 0 or index >= len(collection.fonts):
            raise ValueError(f"Face index {index} is outside {source.name}")
        selected = collection.fonts[index]
        if "glyf" in selected:
            selected["glyf"].removeHinting()
        for table in ("fpgm", "prep", "cvt ", "hdmx", "VDMX", "LTSH", "cvar"):
            if table in selected:
                del selected[table]
        global _extract_directory
        if _extract_directory is None:
            _extract_directory = tempfile.TemporaryDirectory(prefix="jarvisplot-font-")
        output = Path(_extract_directory.name) / f"{digest[:16]}-{index}.ttf"
        selected.save(output)
        output = output.resolve()
    _store(_EXTRACTED, key, (str(output), _stat_key(output)))
    return str(output)


_extract_directory = None


def glyphs_missing(path: Path, text: str, index: int = 0) -> list[str]:
    """Code points with no glyph. An empty string checks nothing.

    Coverage is cached with the face description, so repeated strings do not
    open the font again and do not create a cache entry per string.
    """
    if not text:
        return []
    path = Path(path)
    records = describe_file(path)
    digest = records[0]["sha256"] if records else content_id(path)
    cmap = _CMAP.get((digest, int(index)))
    if cmap is None:
        cmap = _load_cmap(path, int(index), digest)
    missing = []
    for char in text:
        name = cmap.get(ord(char))
        if name is None or name == ".notdef":
            token = f"U+{ord(char):04X}"
            if token not in missing:
                missing.append(token)
    return missing


def _load_cmap(path: Path, index: int, digest: str) -> dict:
    if path.suffix.lower() in {".ttc", ".otc"}:
        with _open_collection(path) as collection:
            font = collection.fonts[index]
            _remember_cmap(digest, index, font)
    else:
        from fontTools.ttLib import TTFont

        with TTFont(str(path)) as font:
            _remember_cmap(digest, index, font)
    return _CMAP.get((digest, index), {})
