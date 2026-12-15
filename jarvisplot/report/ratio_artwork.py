"""Vector specimen for reviewing rectRatio cards at their physical size."""

from __future__ import annotations

import math
from dataclasses import replace

from .boxes import Box, contains, measure_ink, overlaps
from .ops import CircleOp, ClipOp, ImageOp, LineOp, PathOp, RectOp, TextOp
from .ratio_grid import RatioLayout
from .resources import fixture_root


def _model(x):
    background = 13 + 96 * math.exp(-0.026 * (x - 100))
    return background, background + 103 * math.exp(-0.5 * ((x - 125) / 2.65) ** 2)


class RatioArtwork:
    """Keep the simulated spectrum fixed while the reader edits the format."""

    def __init__(self, layout: RatioLayout, fonts):
        self.layout = layout
        self.box = layout.slots
        self.style = layout.appearance
        self.colors = self.style["colors"]
        self.fonts = fonts
        self.ops = []
        self.reserved = []

    def operations(self, width, height, view):
        canvas = self.box["FG01"]
        self.layout.require(
            (canvas.x, canvas.y, canvas.w, canvas.h) == (0, 0, width, height),
            "FG01",
            f"must match the requested {width:g} × {height:g} pt canvas.",
        )
        if view in ("grid", "sides"):
            self._grid()
        self._header()
        self._titles()
        self._panel(False)
        self._panel(True)
        for panel in self.layout.sides.values():
            for side in panel.values():
                self._edge(side)
        for panel in self.layout.sides.values():
            for side in panel.values():
                self._numbers(side)
        self._legend()
        if view == "sides":
            self._identifiers(sides=True)
        if view == "grid":
            self._outlines()
            self._identifiers()
        return tuple(self.ops)

    def _put(self, cid, operations, *, bounds=None, field=""):
        primitives, ink, error = measure_ink(operations, self.fonts)
        b = bounds or self.box[cid]
        self.layout.require(
            not error and ink is not None and contains(b, ink),
            cid,
            f"ink {ink} must fit its {b.w:g} × {b.h:g} pt slot at ({b.x:g}, {b.y:g}).",
            field,
        )
        labels = [p.raw for p in primitives if isinstance(p.operation, TextOp)]
        for i, left in enumerate(labels):
            self.layout.require(
                not any(overlaps(left, right) for right in labels[i + 1 :]),
                cid,
                "has overlapping labels.",
                field,
            )
        # Protect text, symbols, ticks and observations in the grid view.
        # A filled plot path or a guide need not reserve its entire bounds.
        self.reserved.extend(
            p.visible
            for p in primitives
            if p.visible
            and (
                isinstance(p.operation, (TextOp, ImageOp, CircleOp))
                or isinstance(p.operation, LineOp)
                and (
                    not p.data
                    or abs(p.operation.x1 - p.operation.x0) < self.layout.frame.cell
                )
                and p.role != "frame_edge"
            )
        )
        self.ops.extend(operations)

    def _text(self, x, y, value, style, align=0, vertical=False, color="ink"):
        font, size = style["font"], style["size"]
        self.fonts.runs(value, font)
        shift = align * self.fonts.width(value, font, size)
        if vertical:
            y += shift
        else:
            x -= shift
        return TextOp(
            x, y, value, font, size, self.colors[color], role="label", vertical=vertical
        )

    def _header(self):
        title, icon, credit = (self.box[c] for c in ("FT01", "IC01", "CR01"))
        q = self.style["title"]
        dx, dy = q["inset"]
        self._put(
            "FT01", [self._text(title.x + dx, title.y + dy, "Spectrum and ratio", q)]
        )
        self._put(
            "IC01",
            [
                ImageOp(
                    str(fixture_root() / "JarvisHEP.png"),
                    icon.x,
                    icon.y,
                    icon.w,
                    icon.h,
                )
            ],
        )
        self._put(
            "CR01",
            [
                self._text(
                    credit.x + self.style["credit_gap"],
                    credit.y + row["dy"],
                    row["text"],
                    row,
                )
                for row in self.style["credit"]
            ],
        )

    def _titles(self):
        style = self.style["axis_label"]
        for cid, caption in (
            ("YL01", "Events / 2 GeV"),
            ("RL01", "Ratio"),
            ("XL01", "Diphoton mass [GeV]"),
        ):
            b = self.box[cid]
            vertical = cid != "XL01"
            x, y = (b.x + 2, b.y + b.h / 2) if vertical else (b.x + b.w / 2, b.y + 1)
            self._put(cid, [self._text(x, y, caption, style, 0.5, vertical)])

    def _panel(self, ratio):
        v = self.box["RA01" if ratio else "AX01"]
        sides = self.layout.sides["RA01" if ratio else "AX01"]

        def px(x):
            return v.x + sides["bottom"].position(x)

        def py(y):
            return v.y + sides["left"].position(y)

        if ratio:
            guides = [
                LineOp(v.x, py(1), v.right, py(1), self.colors["model"], 0.8, (3, 1.8))
            ]
        else:
            guides = [
                LineOp(
                    v.x,
                    py(value),
                    v.right,
                    py(value),
                    self.colors["rule"],
                    self.style["ticks"]["axis_grid"],
                )
                for value in sides["left"].major.positions
                if value
            ]
        marks = self._marks(px, py, ratio)
        if not ratio:
            self._check_legend(marks)
        ops = tuple(replace(mark, role="series") for mark in guides + marks)
        self._put(
            "RD01" if ratio else "DT01",
            [ClipOp(v.x, v.y, v.w, v.h, ops, role="viewport")],
        )

    def _edge(self, side):
        field = f"sides/{side.name}"
        spine = side.spine()
        if spine:
            self._put(side.panel, [spine], field=field + "/frame")
        ticks = tuple(side.ticks())
        if not ticks:
            return
        # Clip only along the axis, where endpoint strokes straddle corners.
        # Keep the entire normal extent for containment and collision checks.
        canvas = self.box["FG01"]
        b = side.box
        clip = (
            Box(b.x, 0, b.w, canvas.h)
            if side.horizontal
            else Box(0, b.y, canvas.w, b.h)
        )
        for tick in ticks:
            self.layout.require(
                all(
                    0 <= x <= canvas.w and 0 <= y <= canvas.h
                    for x, y in ((tick.x0, tick.y0), (tick.x1, tick.y1))
                ),
                side.panel,
                f"{side.name} ticks leave the canvas.",
                field,
            )
        op = ClipOp(clip.x, clip.y, clip.w, clip.h, ticks, role="viewport")
        primitives, _, _ = measure_ink([op], self.fonts)
        occupied = []
        for p in primitives:
            if p.visible:
                self.layout.require(
                    not any(overlaps(p.visible, previous) for previous in occupied),
                    side.panel,
                    f"{side.name} tick strokes overlap.",
                    field,
                )
                occupied.append(p.visible)
                self.layout.require(
                    not any(
                        overlaps(p.visible, self.box[c])
                        for c in ("FT01", "BR01", "YL01", "XL01", "RL01", "LG01")
                    ),
                    side.panel,
                    f"{side.name} tick overlaps a component.",
                    field,
                )
        self._put(side.panel, [op], bounds=canvas, field=field)

    def _numbers(self, side):
        slot = self.box.get(side.label_slot)
        numbers = list(side.label_ops(self.fonts, slot))
        if not numbers:
            return
        field = f"sides/{side.name}/labels"
        ink, _, _ = measure_ink(numbers, self.fonts)
        protected = [*self.reserved, self.box["AX01"], self.box["RA01"]]
        self.layout.require(
            not any(overlaps(label.raw, b) for label in ink for b in protected),
            side.panel,
            f"{side.name} labels collide with existing ink or a panel.",
            field,
        )
        self._put(side.panel, numbers, bounds=slot or self.box["FG01"], field=field)

    def _marks(self, px, py, ratio):
        import numpy as np

        q = self.style["marks"]
        colors = self.colors
        marks = []
        if not ratio:
            curves = [(px(x), *map(py, _model(x))) for x in np.linspace(100, 160, 321)]
            upper = tuple((x, y) for x, _, y in curves)
            lower = tuple((x, y) for x, y, _ in curves)
            marks.extend(
                [
                    PathOp(
                        upper + lower[::-1],
                        colors["signal"],
                        0.04,
                        colors["signal"],
                        True,
                    ),
                    PathOp(upper, colors["model"], q["model_stroke"]),
                    PathOp(
                        lower,
                        colors["background"],
                        q["background_stroke"],
                        dash=tuple(q["dash"]),
                    ),
                ]
            )
        # The same 30 simulated bins feed both panels.
        rng = np.random.default_rng(84)
        for mass in range(101, 160, 2):
            model = _model(mass)[1]
            n = rng.poisson(model)
            den = model if ratio else 1
            x = px(mass)
            a, b = py((n - math.sqrt(n)) / den), py((n + math.sqrt(n)) / den)
            marks.append(LineOp(x, a, x, b, colors["point"], q["whisker"]))
            for y in (a, b):
                marks.append(
                    LineOp(
                        x - q["cap"], y, x + q["cap"], y, colors["point"], q["whisker"]
                    )
                )
            marks.append(
                CircleOp(x, py(n / den), q["point_radius"], colors["point"], None)
            )
        return marks

    def _check_legend(self, marks):
        legend = self.box["LG01"]
        for mark in marks:
            if isinstance(mark, PathOp):
                clear = all(
                    y > legend.bottom + mark.stroke / 2
                    for x, y in mark.points
                    if legend.x <= x <= legend.right
                )
            else:
                _, ink, error = measure_ink((mark,), self.fonts)
                clear = not error and ink and not overlaps(legend, ink)
            self.layout.require(clear, "LG01", "overlaps the simulated spectrum.")

    def _legend(self):
        style = self.style["legend"]
        q = self.style["marks"]
        names = {
            "point": "Simulated data",
            "model": "Signal + background",
            "background": "Background",
        }
        legend = self.box["LG01"]
        left, top, right, bottom = style["background_inset_pt"]
        width, height = legend.w - left - right, legend.h - top - bottom
        self.layout.require(
            width > 0 and height > 0, "LG01", "has no space for its background."
        )
        self._put(
            "LG01",
            [RectOp(legend.x + left, legend.y + top, width, height, fill="#FFFFFF")],
        )
        for cid in ("LI01", "LI02", "LI03"):
            key = self.layout.spec[cid]["key"]
            color = self.colors[key]
            symbol_id, text_id = "LS" + cid[2:], "LT" + cid[2:]
            symbol, label = self.box[symbol_id], self.box[text_id]
            x, y = symbol.x, symbol.y + symbol.h / 2
            w = style["handle"]
            ops = []
            if key == "point":
                ops.extend(
                    [
                        LineOp(
                            x + w / 2, y - 3.5, x + w / 2, y + 3.5, color, q["whisker"]
                        ),
                        CircleOp(x + w / 2, y, q["point_radius"], color, None),
                    ]
                )
            else:
                dash = tuple(q["dash"]) if key == "background" else None
                ops.append(LineOp(x, y, x + w, y, color, q[key + "_stroke"], dash))
            self._put(symbol_id, ops)
            self._put(
                text_id,
                [
                    self._text(
                        label.x + style["gap"],
                        label.y + label.h / 2 - 3,
                        names[key],
                        style,
                    )
                ],
            )

    def _grid(self):
        f = self.layout.frame
        canvas = self.box["FG01"]
        for x in range(0, int(canvas.w), int(f.pitch_x)):
            if x:
                self.ops.append(
                    RectOp(
                        x - f.gutter, 0, f.gutter, canvas.h, fill=self.colors["gutter"]
                    )
                )
            for i in range(1, int(f.module_w / f.cell)):
                u = x + i * f.cell
                self.ops.append(LineOp(u, 0, u, canvas.h, self.colors["grid"], 0.15))
        for y in range(0, int(canvas.h), int(f.pitch_y)):
            if y:
                self.ops.append(
                    RectOp(
                        0, y - f.gutter, canvas.w, f.gutter, fill=self.colors["gutter"]
                    )
                )
            for i in range(1, int(f.module_h / f.cell)):
                v = y + i * f.cell
                self.ops.append(LineOp(0, v, canvas.w, v, self.colors["grid"], 0.15))
        a = self.box["AX01"]
        self.ops.append(RectOp(a.x, a.bottom, a.w, f.gutter, fill=self.colors["gap"]))

    def _component_color(self, cid):
        key = {
            "F": "rose",
            "B": "rose",
            "I": "rose",
            "C": "rose",
            "A": "model",
            "D": "model",
            "L": "cyan",
            "R": "background",
        }.get(cid[0], "violet")
        return self.colors[key]

    def _outlines(self):
        for cid, b in self.box.items():
            if cid in ("DT01", "RD01"):
                continue
            w = 0.35
            self.ops.append(
                RectOp(
                    b.x + w / 2,
                    b.y + w / 2,
                    b.w - w,
                    b.h - w,
                    stroke=self._component_color(cid),
                    stroke_width=w,
                )
            )

    def _identifiers(self, sides=False):
        """Label each distinct upper-left corner, keeping coincident CIDs together."""
        style = self.style["cid"]
        corners = {}
        by_id = {}
        if sides:
            self.reserved.append(self.box["LG01"])
            for panel in self.layout.sides.values():
                for side in panel.values():
                    by_id[side.cid] = side
                    corners[side.point(side.length / 2, 0)] = [side.cid]
        else:
            for cid, b in self.box.items():
                corners.setdefault((b.x, b.y), []).append(cid)

        for (x, y), ids in sorted(
            corners.items(), key=lambda pair: (-len(pair[1]), pair[0][1], pair[0][0])
        ):
            ids.sort()
            tag = TextOp(
                0,
                0,
                "  ".join(ids),
                style["font"],
                style["size"],
                style["color"],
                role="cid",
            )
            _, ink, error = measure_ink([tag], self.fonts)
            self.layout.require(
                not error and ink is not None,
                ids[0],
                "cannot measure the component ID.",
            )
            width, height = ink.w + 2 * style["padding"], ink.h + 2 * style["padding"]
            if sides:
                side = by_id[ids[0]]
                b = self._side_tag(side, width, height)
                self.layout.require(
                    b is not None,
                    side.panel,
                    f"{side.name} has no space for its ID.",
                    f"sides/{side.name}",
                )
            else:
                outside = self.layout.spec[ids[0]]["kind"] == "LegendEntry"
                b = self._tag_box(x, y, width, height, outside)
                self.layout.require(
                    b is not None, ids[0], "has no clear space for the component ID."
                )
            color = self._component_color(ids[0])
            if not sides and b.y > y:
                self.ops.append(LineOp(max(x, 0.2), y, max(x, 0.2), b.y, color, 0.4))
            self.ops.append(RectOp(b.x, b.y, b.w, b.h, fill=color))
            self.ops.append(
                replace(
                    tag,
                    x=b.x + style["padding"] - ink.x,
                    y=b.y + style["padding"] - ink.y,
                )
            )
            self.reserved.append(b)

    def _side_tag(self, side, w, h):
        # Stay parallel to the edge, just beyond the tips of inward ticks.
        inset = 1 + max(side.major.reach[0], side.minor.reach[0])
        distance = inset + (h if side.horizontal else w) / 2
        for step in range(int(side.length / 2) + 1):
            for sign in (1, -1):
                x, y = side.point(side.length / 2 + sign * step, -distance)
                tag = Box(x - w / 2, y - h / 2, w, h)
                clearance = Box(tag.x - 0.6, tag.y - 0.6, w + 1.2, h + 1.2)
                if contains(side.box, tag) and not any(
                    overlaps(clearance, b) for b in self.reserved
                ):
                    return tag
        return None

    def _tag_box(self, x, y, w, h, outside):
        """Try the corner and its outside edges before following the left border."""
        canvas = self.box["FG01"]
        sides = (x - w, x) if outside else (x, x - w)
        # Try flush positions first. Fall back to the nearest free spot
        # immediately below existing ink, along the same left edge.
        after = sorted(
            {
                b.bottom + 0.2
                for b in self.reserved
                if y < b.bottom <= y + self.layout.frame.module_h
            }
        )
        for top in (y, y - h, *after):
            for left in sides:
                candidate = Box(left, top, w, h)
                if contains(canvas, candidate) and not any(
                    overlaps(candidate, b) for b in self.reserved
                ):
                    return candidate
        return None
