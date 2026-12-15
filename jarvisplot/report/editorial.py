"""Preflight editorial sheets before opening a PDF canvas."""

from __future__ import annotations

from dataclasses import dataclass

from .boxes import Box, as_dict, contains, measure_ink
from .diagnostics import Diagnostic, ReportFailure
from .ops import LineOp, RectOp
from .textflow import text_runs
from .validate import Mark, LayoutValidator, placed_marks


@dataclass(frozen=True)
class Detail:
    operations: tuple
    destination: Box
    x: float
    y: float
    zoom: float


@dataclass(frozen=True)
class Sample:
    rows: tuple
    top: float
    height: float
    design: bool
    layers: tuple


@dataclass(frozen=True)
class Page:
    key: str
    title: str
    commands: tuple
    links: tuple
    records: tuple


class PageBuilder:
    """Accumulate measured operations and addressed samples in body coordinates."""

    def __init__(self, frame, fonts, number, key, title):
        self.frame = frame
        self.fonts = fonts
        self.number = number
        self.key = key
        self.title = title
        self.body = Box(0, 0, frame.content_w, frame.content_h, "body")
        self.paper = Box(-frame.margin_x, -frame.margin_y, frame.paper_w, frame.paper_h, "body")
        self.commands = []
        self.links = []
        self.records = []
        self.marks = []
        self.external = []

    def _record(self, role, box, ink, text=None):
        address = f"{self.key} / {role} / {len(self.records) + 1}"
        self.records.append(dict(sheet=self.number, occurrence_id=address, parent_id=self.key,
                                 role=role, space="body", text=text, allocation=as_dict(box),
                                 content=as_dict(box), ink=as_dict(ink)))
        return address

    def add(self, operations, role, text=None, region=None):
        primitives, ink, error = measure_ink(operations, self.fonts)
        if error:
            raise ReportFailure((Diagnostic(error, "Unknown editorial operation.", sheet=self.number),))
        region = region or self.body
        if ink and not contains(region, ink):
            raise ReportFailure((Diagnostic(
                "REPORT_MANUAL", f"Editorial {role} leaves its region on sheet {self.number}: {text}",
                sheet=self.number, role=role, expected=as_dict(region), actual=as_dict(ink), unit="pt",
            ),))
        address = self._record(role, ink, ink, text)
        if role != "background":
            self.marks.extend(placed_marks(text or address, primitives))
        self.commands.append(tuple(operations))

    def text(self, x, y, value, size, font, color, limit=None, region=None):
        text = str(value)
        ops, width = text_runs(self.fonts, text, font, size, color, x, y, role="editorial")
        if limit is not None and width > limit + 1e-6:
            raise ReportFailure((Diagnostic(
                "REPORT_MANUAL", f"Editorial text is wider than its column: {text}",
                sheet=self.number, actual=width, expected=limit, unit="pt",
            ),))
        # A bearing can cross the text anchor, never the physical sheet.
        self.add(ops, "text", text, region or self.paper)

    def rule(self, x, y, width, color, stroke=0.6):
        self.add((LineOp(x, y, x + width, y, color, stroke),), "rule", region=self.paper)

    def fill(self, x, y, width, height, color):
        self.add((RectOp(x, y, width, height, fill=color),), "background")

    def detail(self, operations, destination, x, y, zoom, panel):
        if zoom <= 0 or not contains(panel, destination) or not contains(self.body, destination):
            raise ReportFailure((Diagnostic("REPORT_MANUAL", "The detail leaves its panel.",
                                            sheet=self.number, actual=as_dict(destination)),))
        # An intentional zoomed crop is an opaque protected slot on the proof.
        owner = self._record("detail", destination, destination)
        self.marks.append(Mark(owner, destination, "detail"))
        self.commands.append(Detail(operations, destination, x, y, zoom))

    def attach(self, marks):
        """Compare separately preflighted groups after final translation."""
        marks = tuple(marks)
        LayoutValidator().check_editorial(self.number, marks, self.external, within=False)
        self.external.extend(marks)

    def finish(self):
        LayoutValidator().check_editorial(self.number, self.marks, self.external)
        return Page(self.key, self.title, tuple(self.commands), tuple(self.links), tuple(self.records))


def paint_pages(pdf, pages, frame, fonts, plan=None):
    from .render.pdf import _prime_fonts, paint_operations, paint_sample

    for page in pages:
        pdf.translate(frame.margin_x, frame.paper_h - frame.margin_y)
        _prime_fonts(pdf, fonts)
        pdf.bookmarkPage(page.key)
        pdf.addOutlineEntry(page.title, page.key)
        for command in page.commands:
            if isinstance(command, Sample):
                paint_sample(pdf, plan, command.rows, command.top, command.height,
                             command.design, command.layers)
            elif isinstance(command, Detail):
                dest = command.destination
                pdf.saveState()
                mask = pdf.beginPath()
                mask.rect(dest.x, -dest.bottom, dest.w, dest.h)
                pdf.clipPath(mask, stroke=0, fill=0)
                pdf.translate(dest.x - command.zoom * command.x, -dest.y + command.zoom * command.y)
                pdf.scale(command.zoom, command.zoom)
                paint_operations(pdf, fonts, command.operations)
                pdf.restoreState()
            else:
                paint_operations(pdf, fonts, command)
        for key, rect in page.links:
            pdf.linkRect("", key, rect, relative=1, thickness=0)
        pdf.showPage()
