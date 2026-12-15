"""One frozen registry for every standard component type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .components import (
    CaptionComponent,
    ColumnsComponent,
    DividerComponent,
    FigureComponent,
    FormulaComponent,
    HeadingComponent,
    LabelComponent,
    ParagraphComponent,
    TableComponent,
)
from .components.page import (
    FooterComponent,
    HeaderComponent,
    PageFieldComponent,
    PageIconComponent,
    PageTextComponent,
)
from .components.rulers import (
    ColumnRulerComponent,
    GridComponent,
    HeightRulerComponent,
    RowRulerComponent,
)
from .contracts import (
    BODY_TYPES,
    HEADING_TYPES,
    PAGE_CHILD_TYPES,
    PAGE_ROOT_TYPES,
    TEXT_TYPES,
    ColumnContent,
    DividerContent,
    FigureContent,
    TableContent,
    TextContent,
    heading_level,
)
from .diagnostics import Diagnostic, ReportFailure
from .styles import (
    parse_column_style,
    parse_divider_style,
    parse_figure_style,
    parse_page_style,
    parse_table_style,
    parse_text_style,
)


@dataclass(frozen=True)
class Registration:
    type: str
    component: type
    parse_content: Callable[[dict[str, Any]], Any]
    parse_style: Callable[[dict[str, Any]], Any]
    placement: str = "flow"


class ComponentRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, Registration] = {}
        self._frozen = False

    def register(self, kind: str, component: type, parse_content, parse_style, placement: str = "flow") -> None:
        if self._frozen:
            raise ReportFailure((Diagnostic(
                "REPORT_UNKNOWN_TYPE",
                "The component registry is frozen.",
                actual=kind,
            ),))
        if kind in self._entries:
            raise ReportFailure((Diagnostic(
                "REPORT_DUPLICATE_CID",
                f"Component type {kind!r} is already registered.",
                actual=kind,
            ),))
        self._entries[kind] = Registration(kind, component, parse_content, parse_style, placement)

    def freeze(self) -> None:
        missing = [kind for kind in BODY_TYPES if kind not in self._entries]
        if missing:
            raise ReportFailure((Diagnostic(
                "REPORT_UNKNOWN_TYPE",
                "The registry is missing standard types.",
                expected=list(BODY_TYPES),
                actual=missing,
            ),))
        self._frozen = True

    @property
    def frozen(self) -> bool:
        return self._frozen

    def require(self, kind: str) -> Registration:
        if not self._frozen:
            raise ReportFailure((Diagnostic("REPORT_UNKNOWN_TYPE", "The registry must be frozen before reading a report."),))
        try:
            return self._entries[kind]
        except KeyError as exc:
            raise ReportFailure((Diagnostic(
                "REPORT_UNKNOWN_TYPE",
                f"Unknown component type {kind!r}.",
                actual=kind,
                expected=sorted(self._entries),
            ),)) from exc

    def known(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def placement_of(self, kind: str) -> str:
        return self.require(kind).placement

    def style_for(self, raw: dict[str, Any]):
        return self.require(raw["type"]).parse_style(raw)

    def component_for(self, kind: str) -> type:
        return self.require(kind).component


def _text(raw: dict[str, Any]) -> TextContent:
    level = heading_level(raw["type"]) if raw["type"] in HEADING_TYPES else None
    return TextContent(raw["text"], level)


def _divider(raw: dict[str, Any]) -> DividerContent:
    del raw
    return DividerContent()


def _table(raw: dict[str, Any]) -> TableContent:
    return TableContent(
        tuple(raw["header"]),
        tuple(tuple(row) for row in raw["rows"]),
    )


def _figure(raw: dict[str, Any]) -> FigureContent:
    return FigureContent(raw["source"], raw["kind"], float(raw["r"]))


def _columns(raw: dict[str, Any]) -> ColumnContent:
    del raw
    return ColumnContent(())


def standard_registry() -> ComponentRegistry:
    registry = ComponentRegistry()
    for kind in TEXT_TYPES:
        component = HeadingComponent if kind in HEADING_TYPES else {
            "label": LabelComponent,
            "paragraph": ParagraphComponent,
            "caption": CaptionComponent,
            "formula": FormulaComponent,
        }[kind]
        registry.register(kind, component, _text, parse_text_style)
    registry.register("divider", DividerComponent, _divider, parse_divider_style)
    registry.register("table", TableComponent, _table, parse_table_style)
    registry.register("figure", FigureComponent, _figure, parse_figure_style)
    registry.register("columns", ColumnsComponent, _columns, parse_column_style)
    page_classes = {
        "page_header": HeaderComponent,
        "page_footer": FooterComponent,
        "page_icon": PageIconComponent,
        "page_text": PageTextComponent,
        "page_field": PageFieldComponent,
        "column_ruler": ColumnRulerComponent,
        "row_ruler": RowRulerComponent,
        "height_ruler": HeightRulerComponent,
        "page_grid": GridComponent,
    }
    for kind in (*PAGE_CHILD_TYPES, *PAGE_ROOT_TYPES):
        placement = "guide" if kind in {"column_ruler", "row_ruler", "height_ruler", "page_grid"} else "page"
        registry.register(kind, page_classes[kind], _not_flow, parse_page_style, placement)
    registry.freeze()
    return registry


def _not_flow(raw: dict[str, Any]) -> Any:
    raise ReportFailure((Diagnostic(
        "REPORT_INVALID_FIELD",
        f"{raw.get('type')!r} is not a flow component.",
        actual=raw.get("type"),
    ),))
