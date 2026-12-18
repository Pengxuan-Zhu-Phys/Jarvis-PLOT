"""Align Matplotlib text to glyph outlines in Jarvis-PLOT figures.

The input anchor, coordinate transform and point size stay unchanged. Matplotlib
owns shaping, wrapping and line spacing. Its layout hook is shared by drawing,
annotations, tight bounds and text measurement. No Matplotlib class is patched.
"""

from contextlib import contextmanager
from functools import lru_cache
from math import cos, radians, sin

from matplotlib import rcParams, rc_context
from matplotlib.axis import Axis, XTick, YTick
from matplotlib.legend import Legend
from matplotlib.offsetbox import HPacker, TextArea
from matplotlib.path import Path
from matplotlib.text import Annotation, Text
from matplotlib.textpath import TextToPath
from matplotlib.transforms import Affine2D, Bbox


@lru_cache(maxsize=4096)
def _outline(label, font, math, angle):
    """Cache physical extents only, never artists, renderers or DPI-specific data."""
    converter = TextToPath()
    # MathText rounds offsets at the requested point size.
    if math is True:
        converter.FONT_SCALE = font.get_size_in_points()
    vertices, codes = converter.get_text_path(font, label, ismath=math)
    if not len(vertices):
        return None
    path = Path(vertices, codes)
    transform = Affine2D().scale(font.get_size_in_points() / converter.FONT_SCALE)
    straight = path.get_extents(transform)
    rotated = path.get_extents(transform.rotate_deg(angle)) if angle else straight
    return straight, rotated


def _aligned(bounds, alignment):
    lo, hi = bounds
    if alignment in ("left", "bottom"):
        return lo
    if alignment in ("right", "top"):
        return hi
    return (lo + hi) / 2


def _ink_layout(text, renderer, native):
    _, rows, frame = native
    # Matplotlib 3.11 groups x/y into one pair. Earlier versions keep
    # separate coordinates and return the last descent as the third result.
    modern = len(rows[0]) == 3
    angle = text.get_rotation()
    c, s = cos(radians(angle)), sin(radians(angle))

    def rotate(x, y):
        return c * x - s * y, s * x + c * y

    scale = renderer.points_to_pixels(1)
    font = text.get_fontproperties().copy()
    origins, shapes = [], []
    for row in rows:
        ox, oy = row[2] if modern else row[2:4]
        origins.append((c * ox + s * oy, -s * ox + c * oy))
        label, math = text._preprocess_math(row[0])
        shapes.append(_outline(label, font, math, angle) if label.strip() else None)
    if not any(shapes):
        return native

    # Keep the native baseline pitch. Align individual lines by visible width.
    horizontal, vertical = text.get_ha(), text.get_va()
    mode = text.get_rotation_mode()
    if mode == "xtick":
        horizontal = text._ha_for_angle(angle)
    elif mode == "ytick":
        vertical = text._va_for_angle(angle)
    multi = text._get_multialignment()

    def at(box, x, y):
        return Bbox.from_extents(
            scale * box.x0 + x,
            scale * box.y0 + y,
            scale * box.x1 + x,
            scale * box.y1 + y,
        )

    local, display = [], []
    for i, shape in enumerate(shapes):
        if shape is None:
            continue
        straight, turned = shape
        x, y = origins[i]
        if len(rows) > 1:
            x = -scale * _aligned(straight.intervalx, multi)
            origins[i] = x, y
        local.append(at(straight, x, y))
        if angle:
            display.append(at(turned, *rotate(x, y)))

    unrotated = local[0] if len(local) == 1 else Bbox.union(local)
    rotated = Bbox.union(display) if angle else unrotated
    bounds = unrotated if mode == "anchor" else rotated
    dx = -_aligned(bounds.intervalx, horizontal)
    # A baseline is an explicit typographic constraint, not an edge.
    dy = 0 if vertical == "baseline" else -_aligned(bounds.intervaly, vertical)
    if mode == "anchor":
        dx, dy = rotate(dx, dy)
    # Older cards use spaces as an explicit indent on the anchored edge.
    if len(rows) == 1:
        label = rows[0][0]
        leading = label[: len(label) - len(label.lstrip())]
        trailing = label[len(label.rstrip()) :]
        indent = (
            leading
            if horizontal == "left"
            else trailing
            if horizontal == "right"
            else ""
        )
        if indent:
            advance = renderer.get_text_width_height_descent(indent, font, False)[0]
            ix, iy = rotate(advance if horizontal == "left" else -advance, 0)
            dx, dy = dx + ix, dy + iy

    shifted = []
    for row, origin in zip(rows, origins):
        x, y = rotate(*origin)
        xy = (x + dx, y + dy)
        shifted.append((*row[:2], xy) if modern else (*row[:2], *xy))
    if modern:
        x, y = rotate(*unrotated.min)
        frame = ((x + dx, y + dy), tuple(unrotated.size))
    return rotated.translated(dx, dy), shifted, frame


class _EditableSVG:
    """Retain SVG text-anchor while compensating the advance width it uses."""

    def __init__(self, renderer):
        self.renderer = renderer

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def draw_text(self, gc, x, y, label, font, angle, ismath=False, mtext=None):
        renderer = self.renderer
        # SVG reconstructs a single line's horizontal anchor from the original
        # artist. Other cases already use the corrected baseline coordinates.
        anchored = (
            mtext is not None
            and not ismath
            and (angle == 0 or mtext.get_rotation_mode() == "anchor")
        )
        if anchored:
            ax, ay = mtext.get_transform().transform(mtext.get_unitless_position())
            c, s = cos(radians(angle)), sin(radians(angle))
            width = renderer.get_text_width_height_descent(label, font, False)[0]
            fraction = {"left": 0, "center": 0.5, "right": 1}[mtext.get_ha()]
            delta = (x - ax) * c + (renderer.height - y - ay) * s + width * fraction
            renderer.writer.start(
                "g", transform=f"translate({delta * c:g} {-delta * s:g})"
            )
        try:
            renderer.draw_text(gc, x, y, label, font, angle, ismath=ismath, mtext=mtext)
        finally:
            if anchored:
                renderer.writer.end("g")


@contextmanager
def _unhinted_text():
    """Force unhinted text unless the active context already disabled hinting.

    Figure rendering sets ``text.hinting`` to ``none`` for the whole draw.
    A second ``rc_context`` on every artist copies the rcParams mapping again.
    Standalone measurement still enters the context and restores it on errors.
    """
    if rcParams["text.hinting"] == "none":
        yield
        return
    with rc_context({"text.hinting": "none"}):
        yield


class _InkLayout:
    def draw(self, renderer):
        # AGG hinting and TextToPath outlines must use the same unhinted face.
        # Matplotlib 3.10 otherwise shifts the bitmap between DPI redraws.
        with _unhinted_text():
            if rcParams["svg.fonttype"] == "none" and hasattr(
                renderer, "_draw_text_as_text"
            ):
                try:
                    return super().draw(_EditableSVG(renderer))
                finally:
                    self._renderer = renderer
            return super().draw(renderer)

    def _get_layout(self, renderer):
        with _unhinted_text():
            native = super()._get_layout(renderer)
            return _ink_layout(self, renderer, native)


class InkText(_InkLayout, Text):
    """A native text artist with ink-aligned line origins."""


class InkAnnotation(_InkLayout, Annotation):
    """Preserve annotation arrow targets and native coordinate resolution."""


class _LegendTextArea(TextArea):
    """Pack the visible label around the key, retaining a consistent row pitch."""

    def get_bbox(self, renderer):
        self._baseline_transform.clear()
        box = self._text._get_layout(renderer)[0]
        em = renderer.points_to_pixels(self._text.get_fontsize())
        padding = max(0, em - box.height) / 2
        return Bbox.from_extents(box.x0, box.y0 - padding, box.x1, box.y1 + padding)


def _align_legend(legend):
    # The publication legend owns explicit slots. Native legends use horizontal
    # packers for handle/text pairs and may put the text on either side.
    for packer in legend.findobj(HPacker):
        for child in packer.get_children():
            if type(child) is TextArea:
                child.__class__ = _LegendTextArea
                packer.align = "center"


def align_text(artist):
    # Axes, ticks and legends keep references to the original objects. Adopt
    # only plain Matplotlib artists, leaving third-party subclasses untouched.
    if type(artist) is Text:
        artist.__class__ = InkText
    elif type(artist) is Annotation:
        artist.__class__ = InkAnnotation


class _InkTick:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        align_text(self.label1)
        align_text(self.label2)


class _InkXTick(_InkTick, XTick):
    pass


class _InkYTick(_InkTick, YTick):
    pass


def align_figure_text(figure):
    """Safe to repeat after a layout pass creates additional tick labels."""
    for artist in figure.findobj(lambda obj: isinstance(obj, (Text, Legend, Axis))):
        if isinstance(artist, Axis):
            # A locator may need additional ticks after resizing or a DPI change.
            tick_type = getattr(artist, "_tick_class", None)
            if tick_type is XTick:
                artist._tick_class = _InkXTick
            elif tick_type is YTick:
                artist._tick_class = _InkYTick
        elif isinstance(artist, Legend):
            _align_legend(artist)
        else:
            align_text(artist)
