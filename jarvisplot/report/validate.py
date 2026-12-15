"""One validator for every placed occurrence.

Ink has to sit inside the content box, and the content box inside the
allocation. A parent union does not excuse a child. Data marks may cross
a viewport; their visible part is what the union keeps. A label cannot
hide inside a clip or a zero-opacity group.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .boxes import (Box, TOLERANCE, _line_bounds, as_dict, contains, measure_ink,
                    overlaps, stroke_hits_box, text_region_escape, translate, union)
from .diagnostics import Diagnostic, ReportFailure
from .ops import LineOp, TextOp


@dataclass(frozen=True)
class Geometry:
    """Local immutable operation bounds. Placement never changes these."""
    operations: tuple
    fonts: Any
    primitives: tuple
    ink: Box | None
    error: str | None


def geometry_for(block, fonts):
    cached = block.geometry
    ops = block.measured.operations
    if cached is not None and cached.operations is ops and cached.fonts is fonts:
        return cached
    return Geometry(ops, fonts, *measure_ink(ops, fonts))


def measured_blocks(blocks, fonts):
    return tuple(replace(b, geometry=geometry_for(b, fonts)) for b in blocks)


@dataclass(frozen=True)
class Mark:
    owner: str
    box: Box
    role: str
    segment: tuple | None = None
    card_pointer: str | None = None

    def hits(self, other):
        if not overlaps(self.box, other.box):
            return False
        if self.segment and not stroke_hits_box(*self.segment, other.box):
            return False
        if other.segment and not stroke_hits_box(*other.segment, self.box):
            return False
        return True


def placed_marks(owner, primitives, x=0, y=0):
    for p in primitives:
        if p.visible is None:
            continue
        op = p.operation
        segment = None
        if isinstance(op, LineOp):
            segment = (op.x0 + x, op.y0 + y, op.x1 + x, op.y1 + y, op.stroke)
        yield Mark(owner, translate(p.visible, x, y, "body"), p.role, segment, getattr(op, "card_pointer", None))


def body_marks(blocks):
    return tuple(mark for b in blocks for mark in placed_marks(
        b.cid, b.geometry.primitives, b.x, b.y
    ))


@dataclass(frozen=True)
class LayoutValidator:
    def check_body(self, blocks, fonts, report_id: str) -> tuple[Diagnostic, ...]:
        diagnostics: list[Diagnostic] = []
        blocks = measured_blocks(blocks, fonts)
        order = {block.cid: index for index, block in enumerate(blocks)}
        for block in blocks:
            diagnostics.extend(self._block(block, fonts, report_id))
        diagnostics.extend(self._siblings(blocks, report_id))
        return tuple(sorted(diagnostics, key=lambda item: _sort_key(item, order)))

    def _block(self, block, fonts, report_id: str) -> list[Diagnostic]:
        content = Box(block.x, block.y, block.w, block.measured.content_h, "body")
        allocation = Box(block.x, block.y, block.w, block.h, "body")
        found: list[Diagnostic] = []
        if content.w < -TOLERANCE or content.h < -TOLERANCE or allocation.h < -TOLERANCE:
            found.append(_diag(block, report_id, "REPORT_INVALID_FIELD", "A box extent is negative.", "frame", content, allocation))
            return found
        if not contains(allocation, content):
            found.append(_diag(
                block, report_id, "REPORT_INK_OVERFLOW",
                f"{block.cid} content is outside its allocation.",
                "frame", content, allocation,
            ))
        primitives, error = block.geometry.primitives, block.geometry.error
        if error:
            found.append(Diagnostic(
                error,
                f"{block.cid} has an operation with no measurable bounds.",
                report_id=report_id,
                cid=block.cid,
                format_id=block.measured.card.format_id,
                pointer=block.measured.identity.pointer,
                source=block.measured.card.origin,
                scope="body",
                sheet=block.page,
                role="geometry",
            ))
            return found
        local = Box(0.0, 0.0, block.w, block.measured.content_h, "local")
        lines = []
        for primitive in primitives:
            op = primitive.operation
            ink = primitive.raw
            if primitive.data and not primitive.concealed:
                ink = primitive.visible
                if ink is None:
                    continue
            if isinstance(op, TextOp):
                # Optical bearings are local to the run. They never waive
                # collision checks between different lines or owners.
                side = text_region_escape(
                    ink, local,
                    slack_above=fonts.ascent_slack(op.font, op.size, registered=op.registered),
                    slack_left=fonts.side_bearing(op.font, op.size, op.text, registered=op.registered),
                )
                if primitive.visible is not None:
                    for previous, peer in lines:
                        if abs(previous.y - op.y) > TOLERANCE and overlaps(peer, ink):
                            found.append(Diagnostic(
                                "REPORT_PAGE_COLLISION", f"{block.cid} text lines overlap.",
                                report_id=report_id, cid=block.cid, peer=block.cid,
                                sheet=block.page, scope="body", role="line", card_pointer="/style/line_height",
                                source=block.measured.card.origin, pointer=block.measured.identity.pointer,
                                expected=as_dict(peer), actual=as_dict(ink), unit="pt",
                            ))
                    lines.append((op, ink))
                if side is None:
                    continue
            elif contains(local, ink):
                continue
            found.append(_diag(block, report_id, "REPORT_INK_OVERFLOW",
                               f"{block.cid} ink leaves its content box.", primitive.role,
                               content, translate(ink, block.x, block.y, "body")))
        return found

    def _siblings(self, blocks, report_id: str) -> list[Diagnostic]:
        # Compare leaves across the whole tree. Container unions are useful
        # for inspection but their empty areas do not reserve painted ink.
        found = []
        rows = []
        for block in blocks:
            slot = Box(block.x, block.y, block.w, block.h, "body")
            marks = tuple(placed_marks(block.cid, block.geometry.primitives, block.x, block.y))
            rows.append((block, slot, marks, union([m.box for m in marks])))
        for i, (left, slot, marks, ink) in enumerate(rows):
            for right, other, peers, other_ink in rows[i+1:]:
                if left.page != right.page:
                    continue
                if left.parent == right.parent and overlaps(slot, other):
                    a, b, role = slot, other, "allocation"
                elif ink and other_ink and overlaps(ink, other_ink):
                    pair = next(((a.box, b.box) for a in marks for b in peers if a.hits(b)), None)
                    if not pair:
                        continue
                    a, b = pair
                    role = "ink"
                else:
                    continue
                found.append(Diagnostic(
                    "REPORT_PAGE_COLLISION", f"{left.cid} {role} overlaps {right.cid}.",
                    report_id=report_id, cid=left.cid, peer=right.cid, scope="body",
                    sheet=left.page, role=role, expected=as_dict(b), actual=as_dict(a), unit="pt",
                    pointer=left.measured.identity.pointer, source=left.measured.card.origin,
                ))
        return found

    def check_editorial(self, sheet, marks, external, *, within=True):
        for index, mark in enumerate(marks):
            peers = (*marks[index+1:], *external) if within else external
            for other in peers:
                if mark.segment and other.segment:
                    continue
                if mark.hits(other):
                    raise ReportFailure((Diagnostic(
                        "REPORT_PAGE_COLLISION", f"{mark.owner} overlaps {other.owner}.",
                        scope="editorial", sheet=sheet, role=mark.role, peer=other.owner,
                        expected=as_dict(other.box), actual=as_dict(mark.box), unit="pt",
                    ),))

    def check_sheet(self, env, report_id, book, protected, labels, strokes, body=()):
        """Check only real strokes against text, never a dimension envelope."""
        found = []

        def compare(a, b, role="guide"):
            if not a.hits(b):
                return
            # Point to the guide card even when the other owner is body text.
            node = book.nodes[a.owner.split(" / ")[0]]
            found.append(Diagnostic(
                "REPORT_PAGE_COLLISION", f"{a.owner} overlaps {b.owner}.",
                report_id=report_id, cid=node.identity.cid, peer=b.owner,
                source=node.card.ref.origin, pointer=node.identity.pointer,
                format_id=node.card.ref.format_id, card_pointer=a.card_pointer or "/style",
                scope="page", sheet=env.sheet, role=role,
                expected=as_dict(b.box), actual=as_dict(a.box), unit="pt",
            ))

        # Nominal line rectangles can be disjoint while accents touch
        # another field. Runs of one field share a baseline and owner.
        for index, mark in enumerate(protected):
            for other in protected[index+1:]:
                if mark.owner != other.owner:
                    compare(mark, other, "band")
            for other in body:
                compare(mark, other, "band")
        for index, mark in enumerate(labels):
            for other in labels[index+1:]:
                if mark.owner != other.owner:
                    compare(mark, other)
            for line in strokes:
                compare(line, mark)
        for mark in (*protected, *body):
            for other in (*labels, *strokes):
                compare(other, mark)
        if found:
            raise ReportFailure(found)


def stroke_collision(owner: str, segment: tuple[float, float, float, float, float], peer: str, peer_box: Box, *, report_id: str | None = None) -> Diagnostic | None:
    """Name a real stroke hit. An overlapping bounding box is not enough."""
    x0, y0, x1, y1, stroke = segment
    line_box = _line_bounds(x0, y0, x1, y1, stroke)
    if not overlaps(line_box, peer_box):
        return None
    if not stroke_hits_box(x0, y0, x1, y1, stroke, peer_box):
        return None
    return Diagnostic(
        "REPORT_PAGE_COLLISION",
        f"{owner} overlaps {peer}.",
        report_id=report_id,
        cid=owner.split(" / ", 1)[0],
        peer=peer,
        scope="page",
        sheet=1,
        role="guide",
        expected={"x": peer_box.x, "y": peer_box.y, "w": peer_box.w, "h": peer_box.h},
        actual={"x": line_box.x, "y": line_box.y, "w": line_box.w, "h": line_box.h},
        unit="pt",
    )


def _diag(block, report_id: str, code: str, message: str, role: str, expected: Box, actual: Box) -> Diagnostic:
    return Diagnostic(
        code,
        message,
        report_id=report_id,
        cid=block.cid,
        format_id=block.measured.card.format_id,
        source=block.measured.card.origin,
        pointer=block.measured.identity.pointer,
        scope="body",
        sheet=block.page,
        role=role,
        expected={"x": expected.x, "y": expected.y, "w": expected.w, "h": expected.h},
        actual={"x": actual.x, "y": actual.y, "w": actual.w, "h": actual.h},
        unit="pt",
    )


def _sort_key(item: Diagnostic, order: dict[str, int]) -> tuple[Any, ...]:
    return (
        item.sheet or 0,
        order.get(item.cid or "", 10**6),
        item.role or "",
        item.code,
        item.pointer or "",
        item.message,
    )
