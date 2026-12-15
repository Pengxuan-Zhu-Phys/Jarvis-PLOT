"""Resolve component format cards.

A catalog is read again for every build. An explicit format that is missing
or incompatible is rejected. The loader does not substitute the default card.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .contracts import FORMAT_SCHEMA, CardRef, ResolvedCard, base_type, validate_schema
from .diagnostics import Diagnostic, ReportFailure
from .jsonio import canonical_bytes, read_json, resolve_under
from .registry import ComponentRegistry


@dataclass(frozen=True)
class FormatCatalog:
    source: str
    folder: Path
    entries: dict[str, str]
    registry: ComponentRegistry
    _cards: dict[str, tuple[dict[str, Any], Path]]

    def resolve(
        self,
        block_type: str,
        requested: str | None,
        *,
        report_id: str,
        cid: str,
        pointer: str,
    ) -> ResolvedCard:
        format_id = requested or block_type
        if format_id not in self.entries:
            raise ReportFailure((Diagnostic(
                "REPORT_MISSING_FORMAT",
                f"{cid} selects unknown format {format_id!r}.",
                report_id=report_id,
                cid=cid,
                format_id=format_id,
                source=self.source,
                pointer=pointer,
                expected=sorted(self.entries),
                actual=format_id,
            ),))
        if base_type(format_id) != block_type:
            raise ReportFailure((Diagnostic(
                "REPORT_FORMAT_TYPE",
                f"{cid} cannot use format {format_id!r} for type {block_type!r}.",
                report_id=report_id,
                cid=cid,
                format_id=format_id,
                source=self.source,
                pointer=pointer,
                expected=block_type,
                actual=format_id,
            ),))
        raw, path = self._cards[format_id]
        if raw.get("type") != block_type:
            raise ReportFailure((Diagnostic(
                "REPORT_FORMAT_TYPE",
                f"{cid} format {format_id!r} is a {raw.get('type')!r} card.",
                report_id=report_id,
                cid=cid,
                format_id=format_id,
                source=str(path),
                pointer="/type",
                expected=block_type,
                actual=raw.get("type"),
            ),))
        if raw.get("schema") != FORMAT_SCHEMA:
            raise ReportFailure((Diagnostic(
                "REPORT_UNSUPPORTED_SCHEMA",
                f"Unsupported format schema {raw.get('schema')!r}.",
                report_id=report_id,
                cid=cid,
                format_id=format_id,
                source=str(path),
                pointer="/schema",
                expected=FORMAT_SCHEMA,
                actual=raw.get("schema"),
            ),))
        try:
            style = self.registry.style_for(raw)
        except ReportFailure as exc:
            raise _stamp(exc, report_id, cid, format_id, str(path), pointer) from exc
        digest = hashlib.sha256(canonical_bytes(raw)).hexdigest()
        ref = CardRef(format_id, FORMAT_SCHEMA, str(path), digest)
        return ResolvedCard(ref, block_type, style)

    def raw(self, format_id: str) -> dict[str, Any]:
        return self._cards[format_id][0]


def load_catalog(path: Path, registry: ComponentRegistry) -> FormatCatalog:
    raw = read_json(path)
    source = str(path)
    validate_schema(raw, "catalog.schema.json", source)
    if raw.get("schema") != "jarvisplot.report-formats/draft-1":
        raise ReportFailure((Diagnostic(
            "REPORT_UNSUPPORTED_SCHEMA",
            f"Unsupported catalog schema {raw.get('schema')!r}.",
            source=source,
            pointer="/schema",
            expected="jarvisplot.report-formats/draft-1",
            actual=raw.get("schema"),
        ),))
    cards: dict[str, tuple[dict[str, Any], Path]] = {}
    for format_id, relative in raw["cards"].items():
        card_path = resolve_under(path.parent, relative, source=source, pointer=f"/cards/{format_id}")
        card = read_json(card_path)
        try:
            validate_schema(card, "format.schema.json", str(card_path))
        except ReportFailure as exc:
            raise _stamp(exc, None, None, format_id, str(card_path), None) from exc
        cards[format_id] = (card, card_path)
    return FormatCatalog(source, path.parent, dict(raw["cards"]), registry, cards)


def _stamp(exc: ReportFailure, report_id: str | None, cid: str | None, format_id: str | None, source: str | None, pointer: str | None) -> ReportFailure:
    items = []
    for item in exc.diagnostics:
        items.append(replace(
            item,
            report_id=item.report_id or report_id,
            cid=item.cid or cid,
            format_id=item.format_id or format_id,
            source=item.source or source,
            pointer=item.pointer or pointer,
        ))
    return ReportFailure(tuple(items))
