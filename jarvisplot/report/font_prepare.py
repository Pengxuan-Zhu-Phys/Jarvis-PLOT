"""Prepare a report font card without registering it in ReportLab.

Document preflight and report rendering both use this selection. A filename
card does not invent a weight. A version 2 card uses the shared resolver.
Every declared fallback is resolved, even when the current text does not need it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .diagnostics import Diagnostic, ReportFailure
from .jsonio import read_json
from .resources import fixture_root

FONT_SCHEMA = "jarvisplot.report-fonts/draft-1"
FONT_SCHEMA_V2 = "jarvisplot.report-fonts/2"
_ALIASES = ("Title", "Body", "Semi", "Reg")
_ALLOWED = set(_ALIASES)


@dataclass(frozen=True)
class PreparedFace:
    """One face the card selected, before ReportLab registration."""

    alias: str
    path: str
    pointer: str
    kind: str
    requested: str | None
    weight: object
    style: str
    status: str
    reason: str | None
    family: str | None
    sha256: str | None
    collection_index: int | None
    weight_ok: bool
    style_ok: bool
    ok: bool


@dataclass(frozen=True)
class PreparedFontCard:
    path: Path
    schema: str | None
    faces: tuple[PreparedFace, ...]
    fallbacks: tuple[PreparedFace, ...]
    diagnostics: tuple[Diagnostic, ...]

    def face(self, alias: str) -> PreparedFace | None:
        for item in self.faces:
            if item.alias == alias:
                return item
        return None

    def fallback(self, alias: str) -> PreparedFace | None:
        for item in self.fallbacks:
            if item.alias == alias:
                return item
        return None


def search_directories(extra: Path | None = None) -> tuple[Path, ...]:
    home = Path.home()
    folders = []
    if extra is not None:
        folders.append(extra)
    folders.extend((
        home / "Library" / "Fonts",
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/System/Library/Fonts"),
        home / ".local" / "share" / "fonts",
        Path("/usr/local/share/fonts"),
        Path("/usr/share/fonts"),
        fixture_root(),
    ))
    return tuple(folders)


def _registered_filename(filename: str) -> Path | None:
    from jarvisplot.fontsys.registry import read_registry, stored_path

    for record in read_registry()["faces"]:
        names = {record.get("filename")} | set(record.get("original_filenames") or [])
        if filename not in names:
            continue
        try:
            path = stored_path(record)
        except ValueError:
            continue
        if path.is_file():
            return path
    return None


def _inside_managed_library(path: Path) -> bool:
    from jarvisplot.fontsys.registry import files_root

    try:
        path.resolve().relative_to(files_root().resolve())
    except (OSError, ValueError):
        return False
    return True


def find_font_file(filename: str, folders: tuple[Path, ...]) -> Path | None:
    """Find a declared filename. Unregistered copies inside the managed tree are ignored."""
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        return None
    for folder in folders:
        if _inside_managed_library(folder):
            continue
        direct = folder / filename
        if direct.is_file() and not _inside_managed_library(direct):
            return direct
    for folder in folders:
        if not folder.is_dir() or _inside_managed_library(folder):
            continue
        for match in folder.rglob(filename):
            if match.is_file() and not _inside_managed_library(match):
                return match
    return _registered_filename(filename)


def _filename_ok(value) -> bool:
    return isinstance(value, str) and bool(value) and Path(value).name == value and "\\" not in value and "/" not in value


def _file_face(alias: str, found: Path, pointer: str, *, requested: str, status: str, reason: str | None,
               kind: str) -> PreparedFace:
    from jarvisplot.fontsys.faces import content_id, describe_file

    described = None
    try:
        records = describe_file(found)
        described = records[0] if records else None
    except ValueError:
        described = None
    return PreparedFace(
        alias=alias,
        path=str(found.resolve()),
        pointer=pointer,
        kind=kind,
        requested=requested,
        weight=described.get("weight") if described else None,
        style=described.get("style") if described else "normal",
        status=status,
        reason=reason,
        family=described.get("family") if described else found.stem,
        sha256=described.get("sha256") if described else content_id(found),
        collection_index=described.get("collection_index") if described else 0,
        weight_ok=True,
        style_ok=True,
        ok=True,
    )


def _embedding(found: Path, pointer: str, source: Path) -> Diagnostic | None:
    from jarvisplot.fontsys.adapters import report_embedding

    status = report_embedding(found)
    if status.get("compatible"):
        return None
    return Diagnostic(
        "REPORT_FONT_INCOMPATIBLE",
        status.get("reason") or f"{found.name} cannot be embedded in a report PDF.",
        source=str(source),
        pointer=pointer,
        actual=str(found),
        hint="Use a TrueType or OpenType font with TrueType outlines, or choose another face.",
    )


def prepare_font_card(card: Path, search: tuple[Path, ...] | None = None) -> PreparedFontCard:
    """Validate and select faces. This does not register a ReportLab font."""
    path = Path(card)
    try:
        data = read_json(path)
    except ReportFailure as exc:
        # Keep the production code, including REPORT_MISSING_FILE. Do not
        # rewrite a missing card as a schema error.
        return PreparedFontCard(path, None, (), (), tuple(exc.diagnostics))
    if not isinstance(data, dict):
        return PreparedFontCard(path, None, (), (), (Diagnostic(
            "REPORT_SCHEMA",
            "The font card must be a JSON object.",
            source=str(path),
            actual=type(data).__name__,
        ),))
    schema = data.get("schema")
    folders = search if search is not None else search_directories()
    if schema == FONT_SCHEMA_V2:
        return _prepare_bound(data, path, folders)
    if schema == FONT_SCHEMA:
        return _prepare_filenames(data, path, folders)
    return PreparedFontCard(path, schema if isinstance(schema, str) else None, (), (), (Diagnostic(
        "REPORT_SCHEMA",
        "The font card must declare schema and faces.",
        source=str(path),
        expected=FONT_SCHEMA,
        actual=schema,
        hint="Use jarvisplot.report-fonts/draft-1 or jarvisplot.report-fonts/2.",
    ),))


def _prepare_bound(data: dict, path: Path, folders: tuple[Path, ...]) -> PreparedFontCard:
    bindings = data.get("bindings")
    permitted = {"schema", "bindings", "fallbacks"}
    diagnostics: list[Diagnostic] = []
    if set(data) - permitted:
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "A version 2 font card accepts schema, bindings, and fallbacks.",
            source=str(path),
            actual=sorted(set(data) - permitted),
            hint="Remove the unsupported field.",
        ))
    if not isinstance(bindings, dict) or set(bindings) != _ALLOWED:
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "The font card must bind Title, Body, Semi, and Reg to a family and weight.",
            source=str(path),
            actual=sorted(bindings) if isinstance(bindings, dict) else bindings,
            hint="Bind Title, Body, Semi, and Reg.",
        ))
    fallbacks = data.get("fallbacks", {})
    if not isinstance(fallbacks, dict) or any(key not in _ALLOWED or not _filename_ok(value) for key, value in fallbacks.items()):
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "Font fallbacks must map an alias to a file name.",
            source=str(path),
            pointer="/fallbacks",
            hint="Map Title, Body, Semi, or Reg to a file name in the font search path.",
        ))
    if diagnostics:
        return PreparedFontCard(path, FONT_SCHEMA_V2, (), (), tuple(diagnostics))
    from jarvisplot.fonts import resolve_font

    faces: list[PreparedFace] = []
    extra: list[PreparedFace] = []
    for alias in _ALIASES:
        spec = bindings[alias]
        pointer = f"/bindings/{alias}"
        if not isinstance(spec, dict) or not isinstance(spec.get("family"), str) or not spec["family"].strip():
            diagnostics.append(Diagnostic(
                "REPORT_INVALID_FIELD",
                f"{alias} must name a family.",
                source=str(path),
                pointer=pointer,
                hint=f"Set bindings.{alias}.family to a family name or alias.",
            ))
            continue
        if set(spec) - {"family", "weight", "style"}:
            diagnostics.append(Diagnostic(
                "REPORT_INVALID_FIELD", f"{alias} accepts only family, weight and style.",
                source=str(path), pointer=pointer,
            ))
            continue
        weight = spec.get("weight", "regular")
        style = spec.get("style", "normal")
        from ..fontsys.card import FontCardUsageError, _validate_value

        try:
            _validate_value("roles.text.weight", weight)
            _validate_value("roles.text.style", style)
            found = resolve_font(spec["family"], weight, style, renderers=("report",))
        except FontCardUsageError as exc:
            diagnostics.append(Diagnostic(
                "REPORT_INVALID_FIELD", f"Invalid font binding for {alias}: {exc}",
                source=str(path), pointer=pointer,
            ))
            continue
        except (OSError, ValueError) as exc:
            diagnostics.append(Diagnostic(
                "REPORT_FONT_MISSING",
                f"Alias {alias} ({spec['family']}) is unresolved: {exc}",
                source=str(path),
                pointer=pointer,
                expected=spec["family"],
                actual=None,
                hint="Install the face or choose a family that resolves.",
            ))
            continue
        if found.get("ok") is False or found.get("status") == "MISSING" or not found.get("file"):
            diagnostics.append(Diagnostic(
                "REPORT_FONT_MISSING",
                found.get("reason") or f"Alias {alias} ({spec['family']}) is not an acceptable face.",
                source=str(path),
                pointer=pointer,
                expected=spec["family"],
                actual={"status": found.get("status"), "weight": found.get("actual_weight"), "file": found.get("file")},
                hint="Request a weight and style that the family actually provides.",
            ))
            continue
        failure = _embedding(Path(found["file"]), pointer, path)
        if failure is not None:
            diagnostics.append(failure)
            continue
        faces.append(PreparedFace(
            alias=alias,
            path=str(Path(found["file"]).resolve()),
            pointer=pointer,
            kind="binding",
            requested=spec["family"],
            weight=weight,
            style=style,
            status=found.get("status") or "EXACT",
            reason=found.get("reason"),
            family=found.get("family"),
            sha256=found.get("sha256"),
            collection_index=found.get("collection_index"),
            weight_ok=bool(found.get("weight_ok", True)),
            style_ok=bool(found.get("style_ok", True)),
            ok=bool(found.get("ok")),
        ))
    if isinstance(fallbacks, dict):
        for alias, filename in fallbacks.items():
            pointer = f"/fallbacks/{alias}"
            found_path = find_font_file(filename, folders)
            if found_path is None:
                diagnostics.append(Diagnostic(
                    "REPORT_FONT_MISSING",
                    f"Install {filename} or pass a font directory. Alias {alias} fallback is unresolved.",
                    source=str(path),
                    pointer=pointer,
                    expected=filename,
                    actual=None,
                    hint="Install the fallback file, or remove it from the font card.",
                ))
                continue
            failure = _embedding(found_path, pointer, path)
            if failure is not None:
                diagnostics.append(failure)
                continue
            extra.append(_file_face(
                alias, found_path, pointer, requested=filename, status="FALLBACK",
                reason=f"Glyph fallback file {filename}.", kind="fallback",
            ))
    return PreparedFontCard(path, FONT_SCHEMA_V2, tuple(faces), tuple(extra), tuple(diagnostics))


def _prepare_filenames(data: dict, path: Path, folders: tuple[Path, ...]) -> PreparedFontCard:
    faces_raw = data.get("faces")
    diagnostics: list[Diagnostic] = []
    if not isinstance(faces_raw, dict):
        return PreparedFontCard(path, FONT_SCHEMA, (), (), (Diagnostic(
            "REPORT_SCHEMA",
            "The font card must declare schema and faces.",
            source=str(path),
            expected=FONT_SCHEMA,
            actual=data.get("schema"),
        ),))
    if set(faces_raw) != _ALLOWED or any(not isinstance(name, str) or not name for name in faces_raw.values()):
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "The font card must map Title, Body, Semi, and Reg to file names.",
            source=str(path),
            actual=sorted(faces_raw),
            hint="Map each of Title, Body, Semi, and Reg to a file name.",
        ))
    alternatives = data.get("alternatives", {})
    if not isinstance(alternatives, dict) or any(
        name not in faces_raw.values() or not _filename_ok(other)
        for name, other in alternatives.items()
    ):
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "Font alternatives must map a primary file name to an alternate file name.",
            source=str(path),
            pointer="/alternatives",
            hint="Map a primary file name to one alternate file name.",
        ))
    fallbacks = data.get("fallbacks", {})
    if not isinstance(fallbacks, dict) or any(key not in _ALLOWED or not _filename_ok(value) for key, value in fallbacks.items()):
        diagnostics.append(Diagnostic(
            "REPORT_INVALID_FIELD",
            "Font fallbacks must map an alias to a file name.",
            source=str(path),
            pointer="/fallbacks",
            hint="Map an alias to a fallback file name.",
        ))
    if diagnostics:
        return PreparedFontCard(path, FONT_SCHEMA, (), (), tuple(diagnostics))
    selected: list[PreparedFace] = []
    extra: list[PreparedFace] = []

    def take(alias: str, filename: str, pointer: str, bucket: list[PreparedFace], alternative: str | None, kind: str) -> None:
        found = find_font_file(filename, folders)
        status = "EXACT"
        reason = None
        requested = filename
        if found is None and alternative:
            found = find_font_file(alternative, folders)
            status = "FALLBACK"
            reason = f"Primary file {filename} is missing; selected declared alternative {alternative}."
            requested = alternative
        if kind == "fallback" and found is not None and status == "EXACT":
            status = "FALLBACK"
            reason = f"Glyph fallback file {filename}."
        if found is None:
            choices = f"{filename} or {alternative}" if alternative else filename
            diagnostics.append(Diagnostic(
                "REPORT_FONT_MISSING",
                f"Install {choices} or pass a font directory. Alias {alias} is unresolved.",
                source=str(path),
                pointer=pointer,
                expected=filename,
                actual=None,
                hint="Install the named file or declare an alternative that is installed.",
            ))
            return
        failure = _embedding(found, pointer, path)
        if failure is not None:
            diagnostics.append(failure)
            return
        bucket.append(_file_face(alias, found, pointer, requested=requested, status=status, reason=reason, kind=kind))

    for alias in _ALIASES:
        take(alias, faces_raw[alias], f"/faces/{alias}", selected, alternatives.get(faces_raw[alias]), "filename")
    for alias, filename in fallbacks.items():
        take(alias, filename, f"/fallbacks/{alias}", extra, None, "fallback")
    return PreparedFontCard(path, FONT_SCHEMA, tuple(selected), tuple(extra), tuple(diagnostics))
