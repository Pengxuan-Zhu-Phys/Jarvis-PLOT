"""Cartesian side components in panel-local coordinates, independent of the data artist."""

from __future__ import annotations

from dataclasses import dataclass

from .boxes import Box
from .ops import LineOp, TextOp

SIDES = ("top", "bottom", "left", "right")


@dataclass(frozen=True)
class TickLevel:
    visible: bool
    direction: str
    length: float
    stroke: float
    color: str
    positions: tuple[float, ...]

    @property
    def reach(self) -> tuple[float, float]:
        """Return inward and outward distances. Length is the full stroke."""
        if not self.visible:
            return 0, 0
        if self.direction == "inout":
            return self.length / 2, self.length / 2
        return (self.length, 0) if self.direction == "in" else (0, self.length)

    @property
    def summary(self):
        return f"{self.direction} / {self.length:g}" if self.visible else "off"


@dataclass(frozen=True)
class FrameEdge:
    visible: bool
    stroke: float
    color: str
    dash: tuple[float, float] | None = None


@dataclass(frozen=True)
class TickLabels:
    visible: bool
    text: tuple[str, ...]
    font: str
    size: float
    color: str
    pad: float


@dataclass(frozen=True)
class AxisSide:
    panel: str
    name: str
    box: Box
    limits: tuple[float, float]
    frame: FrameEdge
    major: TickLevel
    minor: TickLevel
    labels: TickLabels
    tick_slot: str | None
    label_slot: str | None

    @property
    def cid(self):
        return f"{self.panel}.{self.name}"

    @property
    def horizontal(self):
        return self.name in ("top", "bottom")

    @property
    def length(self):
        return self.box.w if self.horizontal else self.box.h

    @property
    def outward(self):
        return max(self.major.reach[1], self.minor.reach[1])

    def point(self, along, outward):
        """Local origin at the top or left endpoint. Positive normal points out."""
        b = self.box
        if self.name == "top":
            return b.x + along, b.y - outward
        if self.name == "bottom":
            return b.x + along, b.bottom + outward
        if self.name == "left":
            return b.x - outward, b.y + along
        return b.right + outward, b.y + along

    def position(self, value):
        low, high = self.limits
        fraction = (value - low) / (high - low)
        return self.length * (fraction if self.horizontal else 1 - fraction)

    def spine(self):
        if not self.frame.visible:
            return None
        w = self.frame.stroke
        return LineOp(
            *self.point(0, -w / 2),
            *self.point(self.length, -w / 2),
            self.frame.color,
            w,
            self.frame.dash,
            role="frame_edge",
            card_pointer=self.pointer("frame"),
        )

    def pointer(self, field):
        return f"/components/{self.panel}/sides/{self.name}/{field}"

    def ticks(self):
        for name, level in (("major", self.major), ("minor", self.minor)):
            if not level.visible:
                continue
            inside, outside = level.reach
            for value in level.positions:
                along = self.position(value)
                yield LineOp(
                    *self.point(along, -inside),
                    *self.point(along, outside),
                    level.color,
                    level.stroke,
                    role=f"{name}_tick",
                    card_pointer=self.pointer(name),
                )

    def label_ops(self, fonts, slot):
        style = self.labels
        if not style.visible:
            return
        font, size = style.font, style.size
        for value, text in zip(self.major.positions, style.text):
            x, y = self.point(self.position(value), self.outward + style.pad)
            fonts.runs(text, font)
            width = fonts.width(text, font, size)
            if self.horizontal:
                x -= width / 2
                if self.name == "top":
                    y -= size
                elif slot:
                    y = slot.y + style.pad
            else:
                bounds = fonts.outline(font, size, text)
                if isinstance(bounds, tuple):
                    y += (bounds[1] + bounds[3]) / 2 - fonts.ascent(font, size)
                if self.name == "left":
                    if slot:
                        x = slot.right - style.pad
                    x -= width
            yield TextOp(
                x,
                y,
                text,
                font,
                size,
                style.color,
                role="tick_label",
                card_pointer=self.pointer("labels"),
            )

    def row(self):
        frame = self.frame
        edge = "dash" if frame.dash else "solid"
        return (
            self.cid,
            "X" if self.horizontal else "Y",
            f"{edge} / {frame.stroke:g}" if frame.visible else "off",
            self.major.summary,
            self.minor.summary,
            f"{self.labels.size:g}" if self.labels.visible else "off",
        )


def resolve_side(layout, panel, name, limits, defaults, slots=(None, None)):
    """Bind the scale supplied by a figure recipe to the styles on one edge."""
    raw = layout.spec[panel]["sides"][name]
    common = layout.appearance["ticks"]
    color = layout.appearance["colors"]["text"]
    edge = raw["frame"]
    frame = FrameEdge(
        edge["visible"],
        edge.get("stroke", common["spine"]),
        edge.get("color", color),
        tuple(edge["dash"]) if "dash" in edge else None,
    )

    def level(key):
        style = raw[key]
        values = tuple(style.get("positions", defaults[key]))
        layout.require(
            all(limits[0] <= x <= limits[1] for x in values),
            panel,
            f"{name} {key} positions must be within {limits}.",
            f"sides/{name}/{key}/positions",
        )
        return TickLevel(
            style["visible"],
            style["direction"],
            style.get("length", common[key]),
            style.get("stroke", common["stroke"]),
            style.get("color", color),
            values,
        )

    major, minor = level("major"), level("minor")
    if major.visible and minor.visible:
        layout.require(
            set(major.positions).isdisjoint(minor.positions),
            panel,
            f"{name} major and minor positions coincide.",
            f"sides/{name}/minor",
        )
    labels = {
        "pad": 2,
        "color": color,
        **layout.appearance["tick_label"],
        **raw["labels"],
    }
    labels["text"] = tuple(labels.get("text", (f"{x:g}" for x in major.positions)))
    layout.require(
        len(labels["text"]) == len(major.positions),
        panel,
        f"{name} requires one label per major position.",
        f"sides/{name}/labels/text",
    )
    return AxisSide(
        panel,
        name,
        layout.slots[panel],
        limits,
        frame,
        major,
        minor,
        TickLabels(**labels),
        *slots,
    )
