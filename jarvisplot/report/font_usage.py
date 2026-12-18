"""Font requests a report or figure actually uses.

This walks the same cards, frames, and style bundles as rendering. It does not
run data generators and it does not write a PDF.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import re
from pathlib import Path
from typing import Any

from .contracts import DRAFT1, DRAFT2, DRAFT3
from .diagnostics import Diagnostic, ReportFailure
from .geometry import load_frame
from .jsonio import read_json, resolve_under
from .load import _report_card
from .page_layout import load_page_book
from .registry import standard_registry
from .resources import fixture_root

_FONT_KEYS = ("fontfamily", "family", "labelfontfamily", "labelfamily")
_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


def collect_font_uses(path: Path, data: Any) -> tuple[list[dict], dict | None, Path | None]:
    """Return font uses, the font card payload, and the card path rendering will load."""
    if not isinstance(data, dict):
        raise ReportFailure((Diagnostic(
            "FONT_DOCUMENT_UNSUPPORTED",
            "The document is not a report or a figure file.",
            source=str(path),
            actual=type(data).__name__,
        ),))
    schema = data.get("schema")
    if schema is not None and not isinstance(schema, str):
        raise ReportFailure((Diagnostic(
            "REPORT_INVALID_FIELD",
            "The schema field must be a schema identifier string.",
            source=str(path),
            pointer="/schema",
            expected=DRAFT3,
            actual=type(schema).__name__,
            hint="Set schema to the draft-3 report schema string and run the font check again.",
        ),))
    if schema in {DRAFT2, DRAFT3} or (schema is None and "blocks" in data and "frame" in data):
        if schema == DRAFT1:
            raise _unsupported(path, schema)
        if schema == DRAFT2 or (schema is None and "style" in data and "formats" not in data):
            return _draft2(path, data), None, None
        return _draft3(path, data)
    if schema == DRAFT1:
        raise _unsupported(path, schema)
    if isinstance(data.get("Figures"), list):
        return _figure_document(path, data), None, None
    if schema is not None:
        raise _unsupported(path, schema)
    raise ReportFailure((Diagnostic(
        "FONT_DOCUMENT_UNSUPPORTED",
        "The document is not a report JSON card or a figure YAML file.",
        source=str(path),
    ),))


def _unsupported(path: Path, schema) -> ReportFailure:
    return ReportFailure((Diagnostic(
        "REPORT_UNSUPPORTED_SCHEMA",
        f"Unsupported report schema {schema!r}.",
        source=str(path),
        pointer="/schema",
        expected=[DRAFT3, DRAFT2],
        actual=schema,
    ),))


def _use(**kwargs) -> dict:
    kwargs.setdefault("dynamic", kwargs.get("text") is None)
    return kwargs


def _draft3(path: Path, raw: dict) -> tuple[list[dict], dict | None, Path | None]:
    from .cards import load_catalog
    from .contracts import validate_schema

    source = str(path)
    validate_schema(raw, "report.schema.json", source)
    root = path.resolve().parent.parent
    frame_path = _report_card(path, raw, "frame", root)
    frame, _frame_raw = load_frame(frame_path)
    catalog = load_catalog(_report_card(path, raw, "formats", root), standard_registry())
    font_card = None
    font_path = None
    if raw.get("fonts"):
        font_path = _report_card(path, raw, "fonts", root)
        font_card = read_json(font_path)
    else:
        font_path = fixture_root() / "fonts.json"
        font_card = read_json(font_path)
    uses: list[dict] = []
    pages = raw["pages"] if "pages" in raw else [raw]
    referenced: list[tuple[str, int, str]] = []
    for index, page in enumerate(pages, start=1):
        _walk_blocks(
            page.get("blocks") or [], uses, catalog=catalog, page=index, source=source,
            prefix=(), referenced=referenced, pointer=f"/pages/{index - 1}/blocks" if "pages" in raw else "/blocks",
        )
    page_numbers = list(range(1, len(pages) + 1)) or [1]
    _page_chrome(frame, uses, document=source, font_card=str(font_path), pages=page_numbers)
    sources = raw.get("sources") or {}
    for source_id, page_number, block_path in referenced:
        spec = sources.get(source_id)
        if not isinstance(spec, dict):
            raise ReportFailure((Diagnostic(
                "REPORT_FIGURE_SOURCE",
                f"Unknown figure source {source_id!r}.",
                source=source,
                pointer=f"/sources/{source_id}",
                actual=source_id,
            ),))
        _source_uses(path, source_id, spec, uses, root=root, page=page_number, block_path=block_path)
    return uses, font_card, font_path


def _walk_blocks(blocks, uses, *, catalog, page, source, prefix, referenced, pointer):
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        cid = block.get("cid")
        kind = block.get("type")
        here = f"{pointer}/{index}"
        chain = (*prefix, cid) if isinstance(cid, str) else prefix
        try:
            card = catalog.resolve(
                kind, block.get("format"), report_id="", cid=cid or "",
                pointer=f"{here}/format" if block.get("format") else here,
            )
        except ReportFailure:
            raise
        style = card.style
        text, dynamic = _block_text(block)
        for field, font in _style_fonts(style):
            if not isinstance(font, str):
                continue
            lines = text.splitlines() if isinstance(text, str) and "\n" in text else [text]
            for line_index, line in enumerate(lines, start=1):
                uses.append(_use(
                    document=source, page=page, component=cid,
                    component_path=" / ".join(part for part in chain if part),
                    source_card=card.ref.origin, field=field if len(lines) == 1 else f"{field} line {line_index}",
                    requested_font=font, weight="normal", style="normal",
                    text=None if dynamic else line, kind="report-alias",
                ))
        block_path = " / ".join(part for part in chain if part)
        if kind == "figure" and isinstance(block.get("source"), str):
            referenced.append((block["source"], page, block_path))
        if kind == "table" and isinstance(block.get("rows"), dict) and isinstance(block["rows"].get("source"), str):
            referenced.append((block["rows"]["source"], page, block_path))
        if kind == "columns":
            for child_index, child in enumerate(block.get("children") or []):
                _walk_blocks(
                    (child or {}).get("blocks") or [], uses, catalog=catalog, page=page, source=source,
                    prefix=chain, referenced=referenced,
                    pointer=f"{here}/children/{child_index}/blocks",
                )


def _block_text(block: dict) -> tuple[str | None, bool]:
    if block.get("type") == "table":
        rows = block.get("rows")
        if isinstance(rows, dict):
            return None, True
        if isinstance(rows, list):
            cells = [block.get("header") or []]
            cells.extend(rows)
            text = "\n".join(" ".join(str(cell) for cell in row) for row in cells if isinstance(row, list))
            return text, False
    text = block.get("text")
    # Body text is literal. A brace is a character, not a template. Page chrome
    # is the only place `{name}` is substituted, and that path uses `_chrome_text`.
    if isinstance(text, str):
        return text, False
    return None, True


def _chrome_text(text: str | None) -> tuple[str | None, bool]:
    """Split a page template into the glyphs that are already known.

    Placeholders match ``bind``: ``{[a-z_]+}``. The static remainder is still
    checked. A string that is only placeholders stays unchecked.
    """
    if not isinstance(text, str):
        return None, True
    dynamic = _PLACEHOLDER.search(text) is not None
    static = _PLACEHOLDER.sub("", text)
    if static == "" and dynamic:
        return None, True
    return static, dynamic


def _style_fonts(style):
    if not is_dataclass(style):
        return
    for field in fields(style):
        if "font" not in field.name:
            continue
        value = getattr(style, field.name)
        if isinstance(value, str):
            yield field.name, value


def _page_chrome(frame, uses, *, document, font_card, pages):
    book = load_page_book(frame)
    texts: dict[str, str] = {}
    for node in book.nodes.values():
        style = node.card.style
        children = getattr(style, "children", None)
        if not children:
            continue
        for child in children:
            if getattr(child, "text", None):
                texts[child.cid] = child.text
    for page in pages or [None]:
        for cid, node in book.nodes.items():
            for field, font in _style_fonts(node.card.style):
                static, dynamic = _chrome_text(texts.get(cid))
                uses.append(_use(
                    document=document, page=page, component=cid, component_path=cid,
                    source_card=node.card.ref.origin, field=field, requested_font=font,
                    weight="normal", style="normal", text=static, dynamic=dynamic,
                    kind="report-alias",
                ))


def _source_uses(path: Path, source_id: str, spec: dict, uses: list[dict], *, root: Path,
                 page: int | None = None, block_path: str = "") -> None:
    kind = spec.get("kind")
    if kind == "publication_yaml":
        card = resolve_under(path.parent, spec["card"], source=str(path), pointer=f"/sources/{source_id}/card", root=root)
        _publication_figure(
            card, spec.get("figure"), spec.get("orientation"), uses, document=str(path),
            report_source=source_id, page=page, block_path=block_path,
        )
        return
    if kind in {"font_alignment", "rectRatio", "publication_pdf"}:
        relative = spec.get("card")
        if isinstance(relative, str):
            card = resolve_under(path.parent, relative, source=str(path), pointer=f"/sources/{source_id}/card", root=root)
            payload = read_json(card)
            _walk_mapping(
                payload, uses, document=str(path), page=page, component=source_id,
                component_path=block_path or source_id, source_card=str(card), prefix=(),
            )
        return
    # Analytical kinds draw with the report font aliases already collected
    # from the figure format card. They do not load another style directory.


def _publication_figure(card: Path, figure_name: str, orientation, uses, *, document: str, report_source: str,
                        page: int | None = None, block_path: str = "") -> None:
    import yaml

    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ReportFailure((Diagnostic("REPORT_FIGURE_SOURCE", f"Cannot read {card.name}: {exc}",
                                        source=str(card)),)) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("Figures"), list):
        raise ReportFailure((Diagnostic("REPORT_FIGURE_SOURCE", "Expected a Figures array.",
                                        source=str(card), pointer="/Figures"),))
    figures = [item for item in payload["Figures"] if isinstance(item, dict) and item.get("name") == figure_name]
    if len(figures) != 1:
        raise ReportFailure((Diagnostic(
            "REPORT_FIGURE_SOURCE",
            f"Expected one figure named {figure_name!r} in {card.name}.",
            source=str(card),
            actual=figure_name,
        ),))
    figure = figures[0]
    _resolved_style(
        figure.get("style"), uses, document=document, component=report_source, source_card=str(card),
        orientation=orientation, page=page, block_path=block_path,
    )
    _walk_mapping(
        figure.get("frame") or {}, uses, document=document, page=page, component=report_source,
        component_path=block_path or str(report_source), source_card=str(card), prefix=("frame",),
    )


def _figure_document(path: Path, data: dict) -> list[dict]:
    uses: list[dict] = []
    for index, figure in enumerate(data.get("Figures") or []):
        pointer = f"/Figures/{index}"
        if not isinstance(figure, dict):
            raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Expected a figure mapping.",
                                            source=str(path), pointer=pointer),))
        if figure.get("enable") is False:
            continue
        name = figure.get("name")
        if (name is not None and not isinstance(name, str)) or not isinstance(figure.get("frame", {}), dict):
            raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Expected a figure name and frame mapping.",
                                            source=str(path), pointer=pointer),))
        _resolved_style(figure.get("style"), uses, document=str(path), component=name, source_card=str(path), orientation=None)
        _walk_mapping(
            figure.get("frame") or {}, uses, document=str(path), page=None, component=name,
            component_path=str(name or ""), source_card=str(path), prefix=("frame",),
        )
    return uses


def _resolved_style(style, uses, *, document, component, source_card, orientation, page=None, block_path="") -> None:
    if not style:
        return
    from ..Figure.style_runtime import resolve_style_bundle_payload
    from ..core_assets import load_styles
    from ..utils.pathing import resolve_project_path

    styles = load_styles(lambda item: str(resolve_project_path(item)))
    try:
        _family, variant, bundle = resolve_style_bundle_payload(styles, style, orientation=orientation)
    except (KeyError, TypeError, ValueError) as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_FIGURE_SOURCE",
            f"Could not resolve style {style!r}: {exc}",
            source=source_card,
            actual=style,
        ),)) from exc
    layout = ((bundle.get("Geometry") or {}).get("publication") or {})
    components = layout.get("components") or {}
    if components:
        _publication_components(
            components, uses, document=document, report_component=component, source_card=source_card,
            variant=variant, page=page, block_path=block_path,
        )
        return
    _walk_mapping(
        bundle, uses, document=document, page=page, component=component,
        component_path=block_path or str(component or variant), source_card=source_card, prefix=(variant,),
    )


def _publication_components(components, uses, *, document, report_component, source_card, variant,
                            page=None, block_path="") -> None:
    del variant

    def chain(cid: str) -> str:
        parts = []
        seen = set()
        current = cid
        while current and current not in seen:
            seen.add(current)
            parts.append(current)
            spec = (components.get(current) or {}).get("spec") or {}
            current = spec.get("parent")
        parts.reverse()
        prefix = [part for part in str(block_path or "").split(" / ") if part]
        if not prefix and report_component:
            prefix = [str(report_component)]
        if prefix and parts and parts[0] == prefix[-1]:
            parts = parts[1:]
        return " / ".join(str(part) for part in [*prefix, *parts] if part)

    for cid, record in components.items():
        spec = (record or {}).get("spec") or {}
        _emit_font_node(
            spec.get("settings") or {}, uses, document=document, page=page, component=cid,
            component_path=chain(cid), source_card=source_card,
        )


def _emit_font_node(node, uses, *, document, page, component, component_path, source_card) -> None:
    if isinstance(node, dict):
        lines = node.get("lines")
        if isinstance(lines, list):
            for index, line in enumerate(lines, start=1):
                if isinstance(line, dict):
                    for key in _FONT_KEYS:
                        family = line.get(key)
                        if isinstance(family, str):
                            text = line.get("text") if isinstance(line.get("text"), str) else None
                            uses.append(_use(
                                document=document, page=page, component=component,
                                component_path=component_path, source_card=source_card,
                                field=f"line {index}", requested_font=family,
                                weight=line.get("fontweight", line.get("weight", "normal")),
                                style=line.get("fontstyle", "normal") if not isinstance(line.get("fontstyle", "normal"), dict) else "normal",
                                text=text, kind="family",
                            ))
        weight = node.get("fontweight", node.get("weight", "normal"))
        style = node.get("fontstyle", node.get("style", "normal"))
        if isinstance(style, dict):
            style = "normal"
        text = node.get("text") if isinstance(node.get("text"), str) else node.get("label") if isinstance(node.get("label"), str) else None
        for key in _FONT_KEYS:
            family = node.get(key)
            if family is None:
                continue
            families = family if isinstance(family, list) else [family]
            if not families or any(not isinstance(item, str) or not item.strip() for item in families):
                raise ReportFailure((Diagnostic(
                    "REPORT_INVALID_FIELD", f"{key} must contain nonempty font names.",
                    source=source_card, cid=component, pointer=component_path,
                ),))
            for family in families:
                uses.append(_use(
                    document=document, page=page, component=component, component_path=component_path,
                    source_card=source_card, field=key, requested_font=family,
                    weight=weight if not isinstance(weight, dict) else "normal",
                    style=style, text=text, kind="family",
                ))
        for key, value in node.items():
            if key == "lines":
                continue
            if isinstance(value, (dict, list)):
                _emit_font_node(
                    value, uses, document=document, page=page, component=component,
                    component_path=component_path, source_card=source_card,
                )
        return
    if isinstance(node, list):
        for item in node:
            _emit_font_node(
                item, uses, document=document, page=page, component=component,
                component_path=component_path, source_card=source_card,
            )


def _walk_mapping(node, uses, *, document, page, component, component_path, source_card, prefix) -> None:
    _emit_font_node(
        node, uses, document=document, page=page, component=component,
        component_path=component_path, source_card=source_card,
    )


def _draft2(path: Path, raw: dict) -> list[dict]:
    source = str(path)
    if raw.get("schema") == DRAFT2:
        from .draft2 import _reject_shape

        _reject_shape(raw, source)
    for field, expected in (("frame", str), ("style", str), ("blocks", list)):
        if not isinstance(raw.get(field), expected):
            raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", f"Invalid {field} in draft-2 report.",
                                            source=source, pointer=f"/{field}"),))
    for block in raw["blocks"]:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Expected a typed report block.",
                                            source=source, pointer="/blocks"),))
    root = path.resolve().parent.parent
    frame_path = resolve_under(path.parent, raw["frame"], source=source, pointer="/frame", root=root)
    frame, _frame_raw = load_frame(frame_path)
    style_path = resolve_under(path.parent, raw["style"], source=source, pointer="/style", root=root)
    styles = read_json(style_path)
    if not isinstance(styles, dict):
        raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Expected a style mapping.",
                                        source=str(style_path)),))
    uses: list[dict] = []
    _walk_mapping(styles, uses, document=source, page=1, component=None, component_path="", source_card=str(style_path), prefix=())
    for index, block in enumerate(raw.get("blocks") or []):
        if not isinstance(block, dict):
            continue
        cid = block.get("cid")
        kind = block.get("type")
        font = (styles.get(kind) or {}).get("font") if isinstance(styles.get(kind), dict) else None
        text = block.get("text") if isinstance(block.get("text"), str) else None
        if isinstance(font, str):
            uses.append(_use(
                document=source, page=1, component=cid, component_path=str(cid or ""),
                source_card=str(style_path), field="font", requested_font=font,
                weight="normal", style="normal", text=text, kind="report-alias",
            ))
    _page_chrome(frame, uses, document=source, font_card="", pages=[1])
    return uses
