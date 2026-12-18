"""Install redistributable fonts into the Jarvis-managed library.

Downloads happen only when the user asks. A failed install leaves the previous
registry and files in place. Proprietary families are not part of the catalog.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from .faces import describe_file, sha256_file
from .registry import files_root, fonts_root, invalidate_caches, library_lock, publish, read_registry, stored_path

_CATALOG = Path(__file__).resolve().parent.parent / "cards" / "fonts" / "catalog.json"
_MAX_BYTES = 64 * 1024 * 1024


class InstallError(ValueError):
    """A font could not be fetched, verified, or registered."""


def catalog_path() -> Path:
    return _CATALOG


def _load_catalog(path: Path | None = None) -> dict:
    import json

    source = path or _CATALOG
    try:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f"Cannot read font catalog {source}: {exc}") from exc
    if data.get("schema_version") != 1 or not isinstance(data.get("archives"), list):
        raise InstallError(f"Font catalog {source} must be schema_version 1 with archives")
    return data


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _fetch(url: str, limit: int = _MAX_BYTES) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        source = Path(unquote(parsed.path))
        if not source.is_file():
            raise InstallError(f"Font catalog file URL does not exist: {url}")
        payload = source.read_bytes()
    elif parsed.scheme == "https":
        request = urllib.request.Request(url, headers={"User-Agent": "Jarvis-PLOT"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read(limit + 1)
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise InstallError(
                f"Could not download {url}: {reason}. "
                "Check the network connection and run `jplot fonts install standard` again."
            ) from exc
    else:
        raise InstallError(f"Font download URL must be https or file, not {parsed.scheme or 'a relative path'}: {url}")
    if len(payload) > limit:
        raise InstallError(f"Download from {url} exceeds {limit} bytes. The catalog hash would not be trusted.")
    return payload


def _require_hash(payload: bytes, expected: str, label: str) -> None:
    actual = _sha256_bytes(payload)
    if actual != expected:
        raise InstallError(
            f"Checksum mismatch for {label}. Expected {expected}, got {actual}. "
            "The file was not registered. Run the install again if the download was interrupted."
        )


def _license_ok(payload: bytes, label: str) -> None:
    text = payload.decode("utf-8", errors="replace")
    if "SIL Open Font License" not in text:
        raise InstallError(
            f"The license for {label} does not mention the SIL Open Font License. "
            "Jarvis will not install that archive."
        )


def _member(payload: bytes, archive: dict, member: str) -> bytes:
    if Path(member).is_absolute() or ".." in Path(member).parts:
        raise InstallError(f"Archive member {member} escapes {archive['id']}")
    fmt = archive.get("format")
    try:
        if fmt == "zip":
            with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
                return bundle.read(member)
        if fmt == "tar.gz":
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as bundle:
                extracted = bundle.extractfile(member)
                if extracted is None:
                    raise KeyError(member)
                return extracted.read()
    except KeyError as exc:
        raise InstallError(f"Archive {archive['id']} has no member {member}. The catalog or the download is wrong.") from exc
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as exc:
        raise InstallError(f"Could not read {archive['id']} as a {fmt} archive: {exc}") from exc
    raise InstallError(f"Unsupported font archive format {fmt!r} in {archive['id']}")


def _stage_archive(archive: dict) -> tuple[list[dict], bytes]:
    payload = _fetch(archive["url"])
    _require_hash(payload, archive["sha256"], archive["id"])
    if archive.get("license_member"):
        license_bytes = _member(payload, archive, archive["license_member"])
    elif archive.get("license_url"):
        license_bytes = _fetch(archive["license_url"])
    else:
        raise InstallError(f"Catalog entry {archive['id']} has no license to verify.")
    _require_hash(license_bytes, archive["license_sha256"], f"{archive['id']} license")
    _license_ok(license_bytes, archive["id"])
    staged = []
    for item in archive["files"]:
        blob = _member(payload, archive, item["member"])
        _require_hash(blob, item["sha256"], item["filename"])
        staged.append({
            "filename": item["filename"],
            "blob": blob,
            "sha256": item["sha256"],
            "license": archive.get("license_spdx") or archive.get("license"),
            "catalog": archive["id"],
            "family": item.get("family"),
            "weight": item.get("weight"),
            "style": item.get("style"),
        })
    return staged, license_bytes


def _canonical(digest: str, filename: str) -> Path:
    """One managed file per content hash. A second filename does not create a copy."""
    directory = files_root() / digest
    if directory.is_dir():
        for existing in directory.iterdir():
            if existing.is_file() and not existing.name.startswith(".") and sha256_file(existing) == digest:
                return existing
    return directory / filename


def _store_bytes(digest: str, filename: str, blob: bytes) -> tuple[Path, bool]:
    destination = _canonical(digest, filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == digest:
        return destination, False
    descriptor, temporary = tempfile.mkstemp(prefix=".font-", dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        temporary_path.write_bytes(blob)
        if sha256_file(temporary_path) != digest:
            raise InstallError(f"Refusing to store {filename}: the copy does not match its checksum.")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination, True


def _rollback(created: list[Path]) -> None:
    """Remove files this attempt created. Registered faces keep their files."""
    from .registry import read_registry, stored_path

    protected = set()
    try:
        for record in read_registry()["faces"]:
            try:
                protected.add(stored_path(record).resolve())
            except (ValueError, OSError):
                continue
    except (OSError, ValueError):
        protected = set()
    for path in created:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in protected or not path.is_file():
            continue
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass


def license_path(archive_id: str) -> Path:
    return fonts_root() / "licenses" / f"{archive_id}.txt"


def _store_license(archive: dict, payload: bytes) -> tuple[Path, bool]:
    destination = license_path(archive["id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == archive["license_sha256"]:
        return destination, False
    descriptor, temporary = tempfile.mkstemp(prefix=".license-", dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        temporary_path.write_bytes(payload)
        if sha256_file(temporary_path) != archive["license_sha256"]:
            raise InstallError(f"Refusing to store the license for {archive['id']}: checksum mismatch.")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination, True


def _materialize(staged: list[dict], created: list[Path] | None = None) -> list[dict]:
    """Copy verified bytes into the managed library and describe the faces."""
    records = []
    files_root().mkdir(parents=True, exist_ok=True)
    for item in staged:
        destination, made = _store_bytes(item["sha256"], item["filename"], item["blob"])
        if made and created is not None:
            created.append(destination)
        described = describe_file(destination)
        names = []
        if item["filename"] != destination.name:
            names.append(item["filename"])
        for face in described:
            if item.get("family") and face["family"].casefold() != item["family"].casefold():
                raise InstallError(
                    f"{item['filename']} identifies itself as {face['family']!r}, "
                    f"not the catalog family {item['family']!r}."
                )
            records.append({
                **face,
                "filename": destination.name,
                "stored": f"{destination.parent.name}/{destination.name}",
                "license": item["license"],
                "catalog": item["catalog"],
                "original_filenames": names,
            })
    return records


def _content_ready(digest: str) -> bool:
    for record in read_registry()["faces"]:
        if record.get("sha256") != digest:
            continue
        try:
            path = stored_path(record)
        except ValueError:
            continue
        if path.is_file() and sha256_file(path) == digest:
            return True
    return False


def _archive_ready(archive: dict) -> bool:
    license_file = license_path(archive["id"])
    if not license_file.is_file() or sha256_file(license_file) != archive.get("license_sha256"):
        return False
    return all(_content_ready(item["sha256"]) for item in archive["files"])


def _plan_entry(archive: dict, item: dict, ready: bool) -> dict:
    return {
        "archive": archive["id"],
        "version": archive.get("version"),
        "license": archive.get("license"),
        "license_sha256": archive.get("license_sha256"),
        "filename": item["filename"],
        "sha256": item["sha256"],
        "family": item.get("family"),
        "weight": item.get("weight"),
        "style": item.get("style"),
        "url": archive["url"],
        "status": "installed" if ready else "missing",
    }


def install_standard(*, dry_run: bool = False, catalog: Path | None = None) -> dict:
    data = _load_catalog(catalog)
    plan = []
    pending = []
    for archive in data["archives"]:
        ready = _archive_ready(archive)
        if not ready:
            pending.append(archive)
        for item in archive["files"]:
            plan.append(_plan_entry(archive, item, ready))
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "catalog": data.get("name", "standard"),
            "files": plan,
            "downloaded": False,
            "message": "Dry run: no files were downloaded or registered.",
        }
    created: list[Path] = []
    records: list[dict] = []
    downloaded = False
    try:
        for archive in pending:
            staged, license_bytes = _stage_archive(archive)
            downloaded = True
            license_file, license_created = _store_license(archive, license_bytes)
            if license_created:
                created.append(license_file)
            records.extend(_materialize(staged, created))
    except InstallError:
        _rollback(created)
        raise
    except Exception as exc:
        _rollback(created)
        raise InstallError(f"Font installation stopped before the registry was updated: {exc}") from exc
    before = {item["id"] for item in read_registry()["faces"]}
    try:
        published = publish(records) if records else {"added": [], "faces": read_registry()["faces"]}
    except Exception:
        _rollback(created)
        raise
    invalidate_caches()
    added = published["added"]
    # The plan above was the pre-download view. Report the files that are
    # actually registered now, so a successful install is not still "missing".
    installed_now = []
    for archive in data["archives"]:
        ready = _archive_ready(archive)
        for item in archive["files"]:
            installed_now.append(_plan_entry(archive, item, ready))
    return {
        "ok": True,
        "dry_run": False,
        "catalog": data.get("name", "standard"),
        "installed": added,
        "unchanged": [record["id"] for record in records if record["id"] in before],
        "count": len(published["faces"]),
        "downloaded": downloaded,
        "files": installed_now,
        "message": "Standard fonts are installed." if added else "Standard fonts were already installed.",
    }


def install_file(path: str | Path, *, dry_run: bool = False) -> dict:
    source = Path(path).expanduser()
    if not source.is_file():
        raise InstallError(
            f"Font file {source} does not exist. Pass a .ttf, .otf, or .ttc path, or run `jplot fonts install standard`."
        )
    try:
        described = describe_file(source)
    except ValueError as exc:
        raise InstallError(str(exc)) from exc
    digest = sha256_file(source)
    existing = {item["id"] for item in read_registry()["faces"]}
    planned = [face["id"] for face in described]
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "source": str(source),
            "sha256": digest,
            "faces": described,
            "unchanged": [face for face in planned if face in existing],
            "downloaded": False,
            "message": "Dry run: the file was not copied.",
        }
    created: list[Path] = []
    try:
        destination, made = _store_bytes(digest, source.name, source.read_bytes())
        if made:
            created.append(destination)
        records = []
        names = [source.name] if source.name != destination.name else []
        for face in describe_file(destination):
            records.append({
                **face,
                "filename": destination.name,
                "stored": f"{destination.parent.name}/{destination.name}",
                "license": None,
                "catalog": "local",
                "original_filenames": names,
            })
        published = publish(records)
    except InstallError:
        _rollback(created)
        raise
    except Exception as exc:
        _rollback(created)
        raise InstallError(f"Font installation stopped before the registry was updated: {exc}") from exc
    invalidate_caches()
    added = published["added"]
    return {
        "ok": True,
        "dry_run": False,
        "source": str(source),
        "sha256": digest,
        "installed": added,
        "unchanged": [face for face in planned if face in existing],
        "path": str(destination),
        "message": "Font installed." if added else "That font file is already installed.",
    }


def remove_face(face_id: str, *, dry_run: bool = False, yes: bool = False, interactive: bool = False) -> dict:
    from .registry import drop_face, is_managed

    record = None
    for item in read_registry()["faces"]:
        if item.get("id") == face_id:
            record = item
            break
    if record is None:
        raise InstallError(
            f"No managed font face {face_id}. Run `jplot fonts list --source managed` to see face ids. "
            "Operating-system fonts are not removed by this command."
        )
    path = stored_path(record)
    if not is_managed(path) or not path.is_file():
        raise InstallError(f"Refusing to delete {path}, which is outside the Jarvis-managed font library.")
    actual = sha256_file(path)
    if actual != record.get("sha256"):
        raise InstallError(
            f"Refusing to delete {path}: its content {actual} does not match the registry face {record.get('sha256')}."
        )
    shared = [
        item.get("id") for item in read_registry()["faces"]
        if item.get("id") != face_id and item.get("stored") == record.get("stored")
    ]
    uses = _alias_uses(record)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "id": face_id,
            "path": str(path),
            "deleted": False,
            "uses": uses,
            "shared_with": shared,
            "file_kept": bool(shared),
            "message": "Dry run: the face was not removed.",
        }
    if not yes:
        if not interactive:
            from .card import FontCardUsageError

            raise FontCardUsageError(
                f"Refusing to remove {face_id} without confirmation. Re-run with --yes, "
                "or use --dry-run to preview the change."
            )
        answer = input(f"Remove managed font {record.get('family')} ({face_id})? [y/N] ")
        if answer.strip().casefold() not in {"y", "yes"}:
            from .card import FontCardUsageError

            raise FontCardUsageError("Font removal cancelled. The library was not changed.")
    removed = drop_face(face_id)
    deleted = False
    target = stored_path(removed)
    if is_managed(target) and target.is_file():
        still_used = any(
            item.get("stored") == removed.get("stored") for item in read_registry()["faces"]
        )
        if not still_used:
            target.unlink()
            deleted = True
            try:
                target.parent.rmdir()
            except OSError:
                pass
    invalidate_caches()
    return {
        "ok": True,
        "dry_run": False,
        "id": face_id,
        "family": removed.get("family"),
        "path": str(target),
        "deleted": deleted,
        "uses": uses,
        "shared_with": shared,
        "file_kept": not deleted and bool(shared),
        "message": "Managed font face removed.",
    }


def _locked(func):
    def wrapped(*args, **kwargs):
        with library_lock():
            return func(*args, **kwargs)

    wrapped.__doc__ = func.__doc__
    wrapped.__name__ = func.__name__
    return wrapped


install_standard = _locked(install_standard)
install_file = _locked(install_file)
remove_face = _locked(remove_face)


def _alias_uses(record: dict) -> list[dict]:
    """Shared aliases and figure roles whose current resolution is this managed face."""
    from .card import ROLES, load_font_card, resolve_role
    from .policy import aliases, requirements_for
    from .resolver import resolve_font

    digest = record.get("sha256")
    index = record.get("collection_index")
    uses = []
    probes = []
    for alias in aliases():
        for spec in requirements_for(alias):
            probes.append((f"@{alias}", spec.get("weight", "normal"), spec.get("style", "normal"), alias, None))
    card = load_font_card()
    for role in ROLES:
        settings = resolve_role(role, card)
        probes.append((settings["family"], settings["weight"], settings.get("style", "normal"), None, role))
    seen = set()
    for family, weight, style, alias, role in probes:
        try:
            resolved = resolve_font(family, weight=weight, style=style)
        except ValueError:
            continue
        if resolved.get("sha256") != digest or resolved.get("collection_index") != index:
            continue
        key = (alias, role, weight)
        if key in seen:
            continue
        seen.add(key)
        uses.append({
            "alias": alias,
            "role": role,
            "weight": weight,
            "status": resolved.get("status"),
        })
    return uses
