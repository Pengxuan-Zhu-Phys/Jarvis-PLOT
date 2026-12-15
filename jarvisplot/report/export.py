"""Write layout, Markdown and an offline Notion plan.

The export describes the body. Page components stay in the page catalog.
``notion_block_id`` is always null: this writer does not claim a remote sync.

Publication replaces a whole generation or restores the previous one.
Between moving an existing file aside and renaming its replacement into
place, a reader can see that one path missing. The gap is a single
rename. Unrelated files are not touched. Writers that share a parent
directory take an advisory lock, in directory order, so two builds cannot
interleave one generation.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .boxes import as_dict, translate, union
from .validate import geometry_for
from .jsonio import canonical_bytes
from .load import ReportDocument, SourceNode

_NOTION = {
    "columns": "column_list",
    "table": "table",
    "figure": "image",
    "caption": "paragraph",
    "label": "paragraph",
    "formula": "paragraph",
    "divider": "divider",
    "paragraph": "paragraph",
    "heading_1": "heading_1",
    "heading_2": "heading_2",
    "heading_3": "heading_3",
}


def publish_bytes(files: dict[Path, bytes]) -> None:
    """Replace one generation, or leave the previous generation in place.

    Each payload is written to a unique temporary file, then swapped into
    its destination. An existing destination is moved aside first. If any
    swap fails, completed swaps are restored and new destinations from
    this call are removed. The original exception is raised again.

    A reader can miss a destination during the rename that replaces it.
    The previous bytes are already in the backup, and the next successful
    call publishes every requested path together.
    """
    if not files:
        return
    parents = sorted({path.parent.resolve() for path in files})
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)
    import fcntl

    handles = []
    try:
        for parent in parents:
            digest = hashlib.sha256(str(parent).encode("utf-8")).hexdigest()[:16]
            lock_path = Path(tempfile.gettempdir()) / f"jarvisplot-publish-{digest}.lock"
            handle = open(lock_path, "a+")
            handles.append(handle)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        _publish_locked(files)
    finally:
        for handle in reversed(handles):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def _publish_locked(files: dict[Path, bytes]) -> None:
    identity = f"{os.getpid()}.{uuid.uuid4().hex}"
    staged: list[Path] = []
    replaced: list[tuple[Path, Path, bool]] = []
    try:
        prepared: list[tuple[Path, Path]] = []
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{identity}.tmp")
            temporary.write_bytes(data)
            staged.append(temporary)
            prepared.append((temporary, path))
        for temporary, path in prepared:
            backup = path.with_name(f".{path.name}.{identity}.bak")
            had = path.exists()
            if had:
                os.replace(path, backup)
            try:
                os.replace(temporary, path)
            except Exception:
                if temporary.exists():
                    temporary.unlink(missing_ok=True)
                if temporary in staged:
                    staged.remove(temporary)
                if had and backup.exists():
                    os.replace(backup, path)
                raise
            if temporary in staged:
                staged.remove(temporary)
            replaced.append((path, backup, had))
    except Exception:
        _rollback(staged, replaced)
        raise
    # Replacements have committed. Cleanup must not restore an older file.
    errors: list[BaseException] = []
    for _path, backup, had in replaced:
        if had and backup.exists():
            try:
                backup.unlink()
            except OSError as exc:
                errors.append(exc)
    if errors:
        raise OSError("Backup cleanup failed after the new generation was committed.") from errors[0]


def _rollback(staged: list[Path], replaced: list[tuple[Path, Path, bool]]) -> None:
    for temporary in staged:
        temporary.unlink(missing_ok=True)
    for path, backup, had in reversed(replaced):
        if had and backup.exists():
            os.replace(backup, path)
        elif not had and path.exists():
            path.unlink()


def card_source(origin):
    """Keep packaged references portable. Inspection also provides the full origin."""
    if not origin:
        return None
    from .resources import fixture_root
    path = Path(origin)
    try:
        return path.relative_to(fixture_root()).as_posix()
    except ValueError:
        return str(path)


def layout_records(blocks, fonts=None) -> list[dict[str, Any]]:
    children: dict[str, list[Any]] = {}
    for block in blocks:
        if block.parent:
            children.setdefault(block.parent, []).append(block)
    ink_by_cid: dict[str, Any] = {}
    if fonts is not None:
        for block in blocks:
            ink_by_cid[block.cid] = _visible_ink(block, fonts)
        by_cid = {block.cid: block for block in blocks}

        def depth(block) -> int:
            seen = 0
            parent = block.parent
            while parent in by_cid:
                seen += 1
                parent = by_cid[parent].parent
            return seen

        for block in sorted(blocks, key=depth, reverse=True):
            if block.type != "columns":
                continue
            boxes = [ink_by_cid[child.cid] for child in children.get(block.cid, []) if ink_by_cid.get(child.cid) is not None]
            ink_by_cid[block.cid] = union(boxes)
    records = []
    for block in blocks:
        measured = block.measured
        record: dict[str, Any] = {
            "cid": block.cid,
            "type": block.type,
            "parent": block.parent,
            "occurrence_id": f"sheet {block.page} / body / {block.cid}",
            "parent_id": f"sheet {block.page} / body / {block.parent}" if block.parent else None,
            "sheet": block.page,
            "scope": "body",
            "pointer": measured.identity.pointer,
            "card_source": card_source(measured.card.origin),
            "x": block.x,
            "y": block.y,
            "w": block.w,
            "content_h": measured.content_h,
            "pad_bottom": measured.pad_bottom,
            "h": block.h,
            "space": "body",
            "allocation": {"x": block.x, "y": block.y, "w": block.w, "h": block.h},
            "content": {"x": block.x, "y": block.y, "w": block.w, "h": measured.content_h},
            "ink": as_dict(ink_by_cid.get(block.cid)) if fonts is not None else None,
            "report_id": measured.identity.report_id,
            "format_id": measured.card.format_id,
            "format_digest": measured.card.digest,
            "lane": block.lane,
        }
        if measured.lines:
            record["lines"] = list(measured.lines)
        if measured.child_heights:
            record["child_heights"] = list(measured.child_heights)
        if measured.splits:
            record["splits"] = list(measured.splits)
        if block.column_index is not None:
            record["column"] = block.column_index + 1
        if measured.source:
            record["source"] = measured.source
        viewport = next((region for region in measured.regions if getattr(region, "role", None) == "viewport"), None)
        if viewport is not None:
            record["figure"] = {
                "content": {"x": 0.0, "y": 0.0, "w": block.w, "h": measured.content_h},
                "viewport": {"x": viewport.x, "y": viewport.y, "w": viewport.w, "h": viewport.h},
            }
        records.append(record)
    return records


def _visible_ink(block, fonts):
    geometry = geometry_for(block, fonts)
    visible = geometry.ink
    if geometry.error or visible is None:
        return None
    return translate(visible, block.x, block.y, "body")


def export_documents(document: ReportDocument, blocks, fonts=None) -> dict[str, bytes]:
    markdown: list[str] = []
    plans: list[dict[str, Any]] = []
    mapping: dict[str, Any] = {}

    def visit(nodes: tuple[SourceNode, ...], parent: str | None = None, column: int | None = None) -> None:
        for order, node in enumerate(nodes):
            anchor = f"<!-- cid={node.cid} -->"
            markdown.append(anchor)
            plan: dict[str, Any] = {
                "cid": node.cid,
                "parent_cid": parent,
                "column": column,
                "index": order,
                "target": _NOTION[node.type],
            }
            plans.append(plan)
            if node.type == "columns" and node.children is not None:
                plan["spans"] = list(node.spans or ())
                for index, group in enumerate(node.children, start=1):
                    span = (node.spans or ())[index - 1]
                    markdown.append(f"<!-- {node.cid} column {index} span {span} -->")
                    visit(group, node.cid, index)
                markdown.append(f"<!-- end={node.cid} -->")
            elif node.type == "table":
                rows = (node.header or (),) + (node.rows or ())
                plan["rows"] = [list(row) for row in rows]
                plan["card"] = node.format_id

                def cells(row: tuple[str, ...]) -> str:
                    return "| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |"

                markdown.append("\n".join([
                    cells(rows[0]),
                    cells(tuple("---" for _ in rows[0])),
                    *[cells(row) for row in rows[1:]],
                ]))
            elif node.type == "figure":
                plan["asset"] = f"figures/{node.cid}.png"
                plan["source"] = node.source
                markdown.append(f"![{node.source}]({plan['asset']})")
            elif node.type == "divider":
                markdown.append("---")
            else:
                text = node.text or ""
                plan["text"] = text
                if node.type.startswith("heading_") and node.type[-1].isdigit():
                    text = "#" * int(node.type[-1]) + " " + text
                elif node.type == "label":
                    text = f"**{text}**"
                elif node.type == "caption":
                    text = f"*{text}*"
                markdown.append(text)
            mapping[node.cid] = {
                "block_type": node.type,
                "pdf_bookmark": f"{node.cid}   {node.type}",
                "markdown": anchor,
                "notion_block_id": None,
                "snapshot_sha256": hashlib.sha256(canonical_bytes(plan)).hexdigest(),
            }

    visit(document.tree)
    notion = {
        "format": "offline-plan",
        "title": document.title,
        "report_id": document.report_id,
        "blocks": plans,
    }
    cid_map = {"report_id": document.report_id, "components": mapping}
    return {
        "layout.json": _json(layout_records(blocks, fonts)),
        "report.md": ("\n\n".join(markdown) + "\n").encode("utf-8"),
        "notion-plan.json": _json(notion),
        "cid-map.json": _json(cid_map),
    }


def _json(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
