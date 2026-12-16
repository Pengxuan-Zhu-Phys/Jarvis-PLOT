"""Immutable report records and JSON Schema validation.

Schema version selects the reader. Draft 2 stays readable through its own
reader. A document that mixes the two contracts is rejected by name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Iterable, Protocol, TypeVar

from .diagnostics import Diagnostic, ReportFailure
from .resources import read_schema

DRAFT1 = "jarvisplot.report/draft-1"
DRAFT2 = "jarvisplot.report/flow-draft-2"
DRAFT3 = "jarvisplot.report/flow-draft-3"
FORMAT_SCHEMA = "jarvisplot.component-format/draft-1"
CATALOG_SCHEMA = "jarvisplot.report-formats/draft-1"
PAGE_SCHEMA = "jarvisplot.page-components/draft-1"

BODY_TYPES = (
    "label",
    "heading_1",
    "heading_2",
    "heading_3",
    "paragraph",
    "caption",
    "formula",
    "divider",
    "table",
    "figure",
    "columns",
)
HEADING_TYPES = ("heading_1", "heading_2", "heading_3")
TEXT_TYPES = ("label", "heading_1", "heading_2", "heading_3", "paragraph", "caption", "formula")
PAGE_CHILD_TYPES = ("page_icon", "page_text", "page_field")
PAGE_ROOT_TYPES = ("page_header", "page_footer", "column_ruler", "row_ruler", "height_ruler", "page_grid")
DRAFT2_ONLY = ("style", "tables", "figures")
DRAFT3_ONLY = ("formats", "ruler", "sources")

StyleT = TypeVar("StyleT")


def base_type(format_id: str) -> str | None:
    for kind in sorted(BODY_TYPES, key=len, reverse=True):
        if format_id == kind or format_id.startswith(kind + "."):
            return kind
    return None


def heading_level(kind: str) -> int:
    if kind not in HEADING_TYPES:
        raise ReportFailure((Diagnostic(
            "REPORT_FORMAT_TYPE",
            f"{kind!r} is not a heading type.",
            actual=kind,
        ),))
    return HEADING_TYPES.index(kind) + 1


@dataclass(frozen=True)
class BlockIdentity:
    report_id: str
    cid: str
    type: str
    pointer: str


@dataclass(frozen=True)
class CardRef:
    format_id: str
    schema: str
    origin: str
    digest: str


@dataclass(frozen=True)
class ResolvedCard(Generic[StyleT]):
    ref: CardRef
    type: str
    style: StyleT


@dataclass(frozen=True)
class TextStyle:
    font: str
    color: str
    size: float
    line_height: float
    right_inset: float
    offset: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class RuleStyle:
    color: str
    stroke: float


@dataclass(frozen=True)
class DividerStyle:
    height: float
    stroke: float
    color: str


@dataclass(frozen=True)
class TableStyle:
    font: str
    color: str
    size: float
    line_height: float
    header_font: str
    header_color: str
    columns: tuple[int, ...]
    header_rule: RuleStyle
    body_rule: RuleStyle
    rule_inset: float


@dataclass(frozen=True)
class FigureStyle:
    span: int
    cells_high: int


@dataclass(frozen=True)
class ColumnStyle:
    spans: tuple[int, ...]


@dataclass(frozen=True)
class PageTextStyle:
    font: str
    size: float
    color: str
    offset: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class PageIconStyle:
    width: float
    height: float
    source: str


@dataclass(frozen=True)
class FieldFace:
    font: str
    size: float
    color: str
    visible: bool = True


@dataclass(frozen=True)
class PageFieldStyle:
    label: FieldFace
    value: FieldFace
    label_offset: tuple[float, float]
    value_offset: tuple[float, float]


@dataclass(frozen=True)
class BandChildSpec:
    cid: str
    format_id: str
    column: int
    dx: float
    dy: float
    visible: bool
    text: str | None = None
    field: str | None = None
    label: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class BandStyle:
    offset: float
    children: tuple[BandChildSpec, ...]


@dataclass(frozen=True)
class RulerFace:
    font: str
    size: float
    color: str
    offset: tuple[float, float]
    visible: bool
    text: str | None = None


@dataclass(frozen=True)
class DimensionFace:
    color: str
    stroke: float
    offset: float
    visible: bool
    cap_pt: float | None = None


@dataclass(frozen=True)
class MarkOverride:
    visible: bool | None
    index: tuple[tuple[str, Any], ...]
    reading: tuple[tuple[str, Any], ...]
    dimension: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class EdgeRulerStyle:
    digits: int
    side_offsets: tuple[tuple[str, float], ...]
    index: RulerFace
    reading: RulerFace
    dimension: DimensionFace
    marks: tuple[tuple[str, MarkOverride], ...]


@dataclass(frozen=True)
class LaneStyle:
    side: str
    label: float
    tick: float
    color: str
    caption: str


@dataclass(frozen=True)
class LegendStyle:
    visible: bool
    clearance: float
    top: float
    bottom: float
    heading_font: str
    heading_size: float
    heading_color: str
    body_font: str
    body_size: float
    body_color: str
    title: str
    title_color: str
    description: str
    scale: str


@dataclass(frozen=True)
class BoxGuide:
    layer: str
    color: str
    stroke: float
    visible: bool
    dash: tuple[float, ...] = ()


@dataclass(frozen=True)
class HeightRulerStyle:
    cid_font: str
    cid_size: float
    cid_color: str
    height_font: str
    height_size: float
    height_color: str
    height_offset: tuple[float, float]
    height_text: str
    tick_font: str
    tick_size: float
    tick_color: str
    tick_label_offset: tuple[float, float]
    major_stroke: float
    minor_stroke: float
    dimension_stroke: float
    ticks_visible: bool
    labels_visible: bool
    lanes: tuple[tuple[str, LaneStyle], ...]
    group_fill: str
    group_stroke: float
    top_stroke: float
    bottom_stroke: float
    bottom_dash: tuple[float, ...]
    legend: LegendStyle
    right_tick_shift: float
    boxes: tuple[BoxGuide, ...] = ()


@dataclass(frozen=True)
class StrokeStyle:
    color: str
    stroke: float


@dataclass(frozen=True)
class GridStyle:
    fill: str
    fine: StrokeStyle
    module: StrokeStyle
    frame: StrokeStyle
    guide: StrokeStyle
    boundary: StrokeStyle
    wash: float


@dataclass(frozen=True)
class TextContent:
    text: str
    level: int | None = None


@dataclass(frozen=True)
class DividerContent:
    pass


@dataclass(frozen=True)
class TableContent:
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


class FigureLayout(Protocol):
    """A card resolved once per report, shared by all views and tables."""

    def operations(self, width: float, height: float, fonts: Any, view: str) -> tuple[object, ...]: ...

    def axis_rows(self, panels: list[str]) -> Iterable[tuple[str, ...]]: ...

    def dimensions(self, components: list[str]) -> Iterable[tuple[str, ...]]: ...


@dataclass(frozen=True)
class FigureContent:
    source_id: str
    kind: str
    r: float = 0.0
    layout: FigureLayout | None = None
    view: str = "artwork"


@dataclass(frozen=True)
class ColumnContent:
    children: tuple[tuple[Any, ...], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RulerSpec:
    step: float
    major: float
    minor_length: float
    major_length: float


@dataclass(frozen=True)
class Region:
    """A local rectangle that must contain the marks assigned to it."""

    x: float
    y: float
    w: float
    h: float
    role: str
    pointer: str | None = None


@dataclass(frozen=True)
class LocalContent:
    content_h: float
    operations: tuple[Any, ...] = ()
    lines: tuple[str, ...] = ()
    children: tuple[Any, ...] = ()
    child_heights: tuple[float, ...] = ()
    splits: tuple[float, ...] = ()
    source: str | None = None
    regions: tuple[Region, ...] = ()


@dataclass(frozen=True)
class MeasuredBlock:
    identity: BlockIdentity
    card: CardRef
    width: float
    content_h: float
    allocated_h: float
    pad_bottom: float
    operations: tuple[Any, ...]
    lines: tuple[str, ...] = ()
    children: tuple[Any, ...] = ()
    child_heights: tuple[float, ...] = ()
    splits: tuple[float, ...] = ()
    source: str | None = None
    regions: tuple[Any, ...] = ()


@dataclass(frozen=True)
class LocalChild:
    local_x: float
    local_y: float
    order: int
    column_index: int | None
    lane: str
    measured: MeasuredBlock


@dataclass(frozen=True)
class PlacedBlock:
    page: int
    x: float
    y: float
    parent: str | None
    column_index: int | None
    order: int
    lane: str
    measured: MeasuredBlock
    geometry: Any = field(default=None, compare=False, repr=False)

    @property
    def cid(self) -> str:
        return self.measured.identity.cid

    @property
    def type(self) -> str:
        return self.measured.identity.type

    @property
    def w(self) -> float:
        return self.measured.width

    @property
    def h(self) -> float:
        return self.measured.allocated_h


@dataclass(frozen=True)
class PageOccurrence:
    """One painted page node. Body CIDs are a separate namespace."""

    sheet: int
    cid: str
    type: str
    format_id: str
    address: str
    x: float
    y: float
    w: float
    h: float
    visible: bool
    allocation: tuple[float, float, float, float] | None = None
    content: tuple[float, float, float, float] | None = None
    ink: tuple[float, float, float, float] | None = None
    role: str = "page"
    scope: str = "page"
    space: str = "sheet"
    parent_id: str | None = None
    operations: tuple[Any, ...] = field(default=(), repr=False)
    pointer: str | None = None
    source: str | None = None


def pointer_from(path: Any) -> str:
    parts: list[str] = []
    for item in path:
        text = str(item).replace("~", "~0").replace("/", "~1")
        parts.append(text)
    return "/" + "/".join(parts) if parts else "/"


def validate_schema(instance: Any, schema_name: str, source: str) -> None:
    """Validate one document against a packaged Draft 2020-12 schema."""
    import jsonschema

    schema = read_schema(schema_name)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda item: (list(item.absolute_path), item.message))
    if not errors:
        return
    flow_blocks = schema_name == "report.schema.json"
    diagnostics = tuple(_schema_diagnostic(error, source, flow_blocks=flow_blocks) for error in errors[:16])
    raise ReportFailure(diagnostics)


def _schema_diagnostic(error: Any, source: str, *, flow_blocks: bool = False) -> Diagnostic:
    # An unknown flow type fails every branch. Name that type instead of the
    # nearest branch the validator happened to compare.
    if flow_blocks and error.validator == "oneOf" and isinstance(error.instance, dict):
        kind = error.instance.get("type")
        if isinstance(kind, str) and kind not in BODY_TYPES:
            return Diagnostic(
                "REPORT_UNKNOWN_TYPE",
                f"Unknown component type {kind!r}.",
                source=source,
                pointer=pointer_from(list(error.absolute_path) + ["type"]),
                actual=kind,
            )
    chosen = error
    if error.validator == "oneOf" and error.context:
        chosen = min(error.context, key=lambda item: (-len(list(item.absolute_path)), item.message))
    pointer = pointer_from(chosen.absolute_path)
    code = "REPORT_SCHEMA"
    message = chosen.message
    actual = chosen.instance if not isinstance(chosen.instance, (dict, list)) else None
    if chosen.validator == "additionalProperties":
        code = "REPORT_INVALID_FIELD"
        unexpected = _unexpected(chosen)
        if unexpected:
            if any(name in DRAFT2_ONLY or name in DRAFT3_ONLY for name in unexpected):
                code = "REPORT_MIXED_CONTRACT"
            message = f"Unknown or incompatible field {unexpected[0]!r}."
            actual = unexpected[0]
            pointer = f"{pointer.rstrip('/')}/{unexpected[0]}" if pointer != "/" else f"/{unexpected[0]}"
        else:
            message = f"Unknown field at {pointer}."
    elif chosen.validator in {"const", "enum", "pattern", "type", "required", "minLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}:
        code = "REPORT_INVALID_FIELD"
    return Diagnostic(
        code,
        message,
        source=source,
        pointer=pointer,
        actual=actual,
    )


def _unexpected(error: Any) -> list[str]:
    import re

    return re.findall(r"'([^']+)'", str(error.message))
