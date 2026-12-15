"""Tables measure each cell with the face that will paint it."""

from __future__ import annotations

from dataclasses import dataclass

from ..boxes import Box, stroke_hits_box, text_region_escape, _line_bounds, _text_bounds
from ..contracts import LocalContent, Region, TableContent, TableStyle
from ..diagnostics import Diagnostic, ReportFailure
from ..ops import LineOp, TextOp
from .base import AbstractComponent


@dataclass(frozen=True)
class TableComponent(AbstractComponent[TableContent, TableStyle]):
    def _measure(self, ctx) -> LocalContent:
        style = self.card.style
        header = self.content.header
        body = self.content.rows
        if len(header) != len(style.columns):
            raise ReportFailure((Diagnostic(
                "REPORT_TABLE_SPAN",
                "The header needs one label for each field span.",
                expected=len(style.columns),
                actual=len(header),
            ),))
        if sum(style.columns) != ctx.span:
            raise ReportFailure((Diagnostic(
                "REPORT_TABLE_SPAN",
                "Table field spans must fill the parent span.",
                expected=ctx.span,
                actual=sum(style.columns),
                unit="column",
            ),))
        rows = (header, *body)
        operations: list[object] = []
        regions: list[Region] = []
        problems: list[Diagnostic] = []
        for row_index, cells in enumerate(rows):
            if len(cells) != len(style.columns):
                raise ReportFailure((Diagnostic(
                    "REPORT_TABLE_CELL",
                    f"Row {row_index} does not have one cell per field.",
                    pointer=f"{self.identity.pointer}/rows/{row_index}",
                    expected=len(style.columns),
                    actual=len(cells),
                ),))
            font = style.header_font if row_index == 0 else style.font
            color = style.header_color if row_index == 0 else style.color
            top = row_index * style.line_height
            row_box = Box(0.0, top, ctx.width, style.line_height)
            cell_inks: list[tuple[int, Box]] = []
            x = 0.0
            for field_index, (cell, span) in enumerate(zip(cells, style.columns)):
                limit = ctx.frame.column_width(span)
                pointer = f"{self.identity.pointer}/rows/{max(row_index - 1, 0)}/{field_index}"
                try:
                    runs = ctx.fonts.runs(cell, font)
                except ReportFailure as exc:
                    problems.extend(exc.diagnostics)
                    x += ctx.frame.pitch_x * span
                    continue
                if sum(ctx.fonts.width(fragment, font, style.size, registered=registered) for fragment, registered in runs) > limit:
                    problems.append(Diagnostic(
                        "REPORT_TABLE_CELL",
                        f"Row {row_index} field {field_index} does not fit.",
                        pointer=pointer,
                        expected=limit,
                        actual=cell,
                        unit="pt",
                    ))
                primary = ctx.fonts.face(font).registered
                cursor = x
                for fragment, registered in runs:
                    name = None if registered == primary else registered
                    operation = TextOp(cursor, top, fragment, font, style.size, color, role="cell", registered=name)
                    operations.append(operation)
                    ink = _text_bounds(operation, ctx.fonts)
                    region = Box(x, top, limit, style.line_height)
                    if isinstance(ink, Box):
                        side = text_region_escape(
                            ink,
                            region,
                            slack_above=ctx.fonts.ascent_slack(font, style.size, registered=name),
                            slack_left=ctx.fonts.side_bearing(font, style.size, fragment, registered=name),
                        )
                        if side is not None:
                            problems.append(Diagnostic(
                                "REPORT_INK_OVERFLOW",
                                f"Row {row_index} field {field_index} glyphs extend past the {side} of the cell.",
                                pointer=pointer,
                                role="cell",
                                expected={"x": region.x, "y": region.y, "w": region.w, "h": region.h},
                                actual={"x": ink.x, "y": ink.y, "w": ink.w, "h": ink.h, "side": side},
                                unit="pt",
                            ))
                        cell_inks.append((field_index, ink))
                    cursor += ctx.fonts.width(fragment, font, style.size, registered=registered)
                regions.append(Region(x, top, limit, style.line_height, "cell", pointer))
                x += ctx.frame.pitch_x * span
            rule = style.header_rule if row_index == 0 else style.body_rule
            rule_y = top + style.line_height - style.rule_inset
            rule_op = LineOp(0.0, rule_y, ctx.width, rule_y, rule.color, rule.stroke, role="rule")
            operations.append(rule_op)
            rule_ink = _line_bounds(rule_op.x0, rule_op.y0, rule_op.x1, rule_op.y1, rule_op.stroke)
            if not (rule_ink.y >= row_box.y - 1e-6 and rule_ink.bottom <= row_box.bottom + 1e-6):
                problems.append(Diagnostic(
                    "REPORT_INK_OVERFLOW",
                    f"Row {row_index} rule does not sit inside the row.",
                    pointer=f"{self.identity.pointer}/rows/{row_index}",
                    role="rule",
                    expected={"y": row_box.y, "h": row_box.h},
                    actual={"y": rule_ink.y, "h": rule_ink.h},
                    unit="pt",
                ))
            for field_index, ink in cell_inks:
                if not stroke_hits_box(rule_op.x0, rule_op.y0, rule_op.x1, rule_op.y1, rule_op.stroke, ink):
                    continue
                problems.append(Diagnostic(
                    "REPORT_PAGE_COLLISION",
                    f"Row {row_index} rule crosses field {field_index}.",
                    pointer="/style/rule_inset",
                    card_pointer="/style/rule_inset",
                    role="rule",
                    peer=f"row {row_index} field {field_index}",
                    expected={"row": row_index, "field": field_index, "rule_inset": style.rule_inset},
                    actual={"x": ink.x, "y": ink.y, "w": ink.w, "h": ink.h, "rule_y": rule_y},
                    unit="pt",
                ))
        if problems:
            raise ReportFailure(tuple(problems))
        return LocalContent(style.line_height * len(rows), tuple(operations), regions=tuple(regions))
