"""Header, footer, icon, text and field components.

Positions come from the band card: a column anchor plus dx and dy. Painting
these nodes never changes the body flow.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..contracts import (
    BandStyle,
    BlockIdentity,
    LocalContent,
    PageFieldStyle,
    PageIconStyle,
    PageOccurrence,
    PageTextStyle,
)
from ..diagnostics import Diagnostic, ReportFailure
from ..ops import ImageOp
from ..page_env import BandContent, LeafContent, PageDraw, PageEnv, address, bind, place_text
from .base import AbstractComponent


def _refuse_flow(identity: BlockIdentity) -> LocalContent:
    raise ReportFailure((Diagnostic(
        "REPORT_INVALID_FIELD",
        f"{identity.cid} is a page component and cannot join the body flow.",
        report_id=identity.report_id,
        cid=identity.cid,
    ),))


def _occurrence(env: PageEnv, identity: BlockIdentity, format_id: str, visible: bool, box: tuple[float, float, float, float] | None = None) -> PageOccurrence:
    x = y = w = h = 0.0
    if box is not None:
        x, y, w, h = box
    return PageOccurrence(env.sheet, identity.cid, identity.type, format_id, address(env.sheet, identity.cid), x, y, w, h, visible)


@dataclass(frozen=True)
class PageIconComponent(AbstractComponent[LeafContent, PageIconStyle]):
    kind = "page_icon"
    placement = "page"

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse_flow(self.identity)

    def compose(self, env: PageEnv, x: float, y: float) -> PageDraw:
        style = self.card.style
        name = bind(style.source, env.values, cid=self.identity.cid, source=self.card.ref.origin)
        path = _icon_file(env, name, self.identity.cid)
        box = (x, y, style.width, style.height)
        operation = ImageOp(path, x, y, style.width, style.height)
        return PageDraw((operation,), ((self.identity.cid, *box),), (_occurrence(env, self.identity, self.card.ref.format_id, True, box),))


@dataclass(frozen=True)
class PageTextComponent(AbstractComponent[LeafContent, PageTextStyle]):
    kind = "page_text"
    placement = "page"

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse_flow(self.identity)

    def compose(self, env: PageEnv, x: float, y: float) -> PageDraw:
        if self.content.text is None:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BINDING",
                f"{self.identity.cid} needs text.",
                cid=self.identity.cid,
                source=self.card.ref.origin,
            ),))
        value = bind(self.content.text, env.values, cid=self.identity.cid, source=self.card.ref.origin)
        style = self.card.style
        operations, box = place_text(env, x, y, value, style.font, style.size, style.color, style.offset, cid=self.identity.cid)
        return PageDraw(operations, ((self.identity.cid, *box),), (_occurrence(env, self.identity, self.card.ref.format_id, True, box),))


@dataclass(frozen=True)
class PageFieldComponent(AbstractComponent[LeafContent, PageFieldStyle]):
    kind = "page_field"
    placement = "page"

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse_flow(self.identity)

    def compose(self, env: PageEnv, x: float, y: float) -> PageDraw:
        label = self.content.label
        if label is None and self.content.field is not None:
            label = env.values.get("labels", {}).get(self.content.field)
        if label is None or self.content.value is None:
            raise ReportFailure((Diagnostic(
                "REPORT_PAGE_BINDING",
                f"{self.identity.cid} needs a label and a value template.",
                cid=self.identity.cid,
                source=self.card.ref.origin,
                actual=self.content.field,
            ),))
        value = bind(self.content.value, env.values, cid=self.identity.cid, source=self.card.ref.origin)
        style = self.card.style
        operations = []
        boxes = []
        for key, text, face, offset in (
            ("label", label, style.label, style.label_offset),
            ("value", value, style.value, style.value_offset),
        ):
            if not face.visible:
                continue
            drawn, box = place_text(env, x + offset[0], y + offset[1], text, face.font, face.size, face.color, (0.0, 0.0), cid=self.identity.cid)
            operations.extend(replace(op, role=key, card_pointer=f"/style/{key}_offset") for op in drawn)
            boxes.append((self.identity.cid, *box))
        union = _union(boxes)
        return PageDraw(tuple(operations), tuple(boxes), (_occurrence(env, self.identity, self.card.ref.format_id, True, union),))


@dataclass(frozen=True)
class PageBandComponent(AbstractComponent[BandContent, BandStyle]):
    header = False

    def _measure(self, ctx) -> LocalContent:
        del ctx
        return _refuse_flow(self.identity)

    def compose(self, env: PageEnv) -> PageDraw:
        frame = env.frame
        top = -frame.margin_y if self.header else env.content_h
        origin = top + self.card.style.offset
        operations = []
        boxes: list[tuple[str, float, float, float, float]] = []
        occurrences = [_occurrence(env, self.identity, self.card.ref.format_id, True, (0.0, top, frame.content_w, frame.margin_y))]
        occupied: list[tuple[str, tuple[float, float, float, float]]] = []
        for child in self.content.children:
            if not child.visible:
                occurrences.append(_occurrence(env, child.component.identity, child.component.card.ref.format_id, False))
                continue
            anchor_x = (child.column - 1) * frame.pitch_x + child.dx
            anchor_y = origin + child.dy
            drawn = child.component.compose(env, anchor_x, anchor_y)
            for cid, left, box_y, width, height in drawn.boxes:
                if left < 0 or left + width > frame.content_w + 1e-6 or box_y < top or box_y + height > top + frame.margin_y:
                    raise ReportFailure((Diagnostic(
                        "REPORT_PAGE_BOUNDS",
                        f"{cid} falls outside its page band.",
                        cid=cid,
                        source=child.component.card.ref.origin,
                        unit="pt",
                    ),))
                for other, (ox, oy, ow, oh) in occupied:
                    if min(left + width, ox + ow) > max(left, ox) + 1e-6 and min(box_y + height, oy + oh) > max(box_y, oy) + 1e-6:
                        raise ReportFailure((Diagnostic(
                            "REPORT_PAGE_COLLISION",
                            f"{cid} overlaps {other}.",
                            cid=cid,
                            expected=other,
                            actual=cid,
                        ),))
                occupied.append((cid, (left, box_y, width, height)))
            operations.extend(drawn.operations)
            boxes.extend(drawn.boxes)
            occurrences.extend(replace(item, operations=drawn.operations, parent_id=occurrences[0].address,
                                       role=item.type) for item in drawn.occurrences)
        return PageDraw(tuple(operations), tuple(boxes), tuple(occurrences))


@dataclass(frozen=True)
class HeaderComponent(PageBandComponent):
    kind = "page_header"
    placement = "page"
    header = True


@dataclass(frozen=True)
class FooterComponent(PageBandComponent):
    kind = "page_footer"
    placement = "page"
    header = False


def _union(boxes: list[tuple[str, float, float, float, float]]) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    left = min(item[1] for item in boxes)
    top = min(item[2] for item in boxes)
    right = max(item[1] + item[3] for item in boxes)
    bottom = max(item[2] + item[4] for item in boxes)
    return left, top, right - left, bottom - top


def _icon_file(env: PageEnv, name: str, cid: str) -> str:
    from pathlib import Path

    from ..resources import packaged_icon

    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ReportFailure((Diagnostic(
            "REPORT_PATH",
            f"{cid} icon must stay inside the frame directory.",
            cid=cid,
            actual=name,
        ),))
    folder = Path(env.frame.folder)
    local = (folder / path).resolve()
    if local.is_file() and local.is_relative_to(folder.resolve()):
        return str(local)
    packaged = packaged_icon()
    if packaged is not None and packaged.is_file() and packaged.name == path.name:
        return str(packaged)
    raise ReportFailure((Diagnostic(
        "REPORT_MISSING_FILE",
        f"{cid} is missing icon {name!r}.",
        cid=cid,
        actual=name,
    ),))
