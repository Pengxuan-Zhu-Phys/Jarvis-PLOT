"""Compare painted glyphs with physical anchors independently of text metrics."""

from io import BytesIO
import re
from xml.etree import ElementTree

import fitz
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pytest

from jarvisplot.Figure.ink import align_figure_text


def painted_box(image, pixels_per_point):
    rows, cols = np.nonzero(image < 128)
    return (
        np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        / pixels_per_point
    )


@pytest.mark.parametrize(
    "label,ha,va,angle,mode",
    [
        ("Powered by", "right", "top", 0, "default"),
        ("Jarvis-HEP", "right", "bottom", 0, "default"),
        ("0.61", "center", "center", 0, "default"),
        ("Ag\nHi", "left", "bottom", 0, "default"),
        ("Time (s)", "center", "center", 90, "anchor"),
        ("Velocity", "right", "top", 90, "anchor"),
        ("Agy", "right", "top", 40, "default"),
        (r"$x_i^2$", "left", "top", 0, "default"),
        (r"$\frac{1}{2}$", "right", "bottom", 0, "default"),
    ],
)
def test_pdf_ink_uses_declared_anchor(label, ha, va, angle, mode):
    fig = Figure(figsize=(2, 2))
    fig.text(
        0.5,
        0.5,
        label,
        ha=ha,
        va=va,
        fontsize=10,
        family="DejaVu Sans",
        rotation=angle,
        rotation_mode=mode,
    )
    align_figure_text(fig)
    pdf = BytesIO()
    fig.savefig(pdf, format="pdf")
    with fitz.open("pdf", pdf.getvalue()) as doc:
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(12, 12), colorspace=fitz.csGRAY)
        pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        left, top, right, bottom = painted_box(pixels, 12)
    if mode == "anchor" and angle == 90:
        # In page coordinates local right points up, local top points left.
        left, right, top, bottom = 144 - bottom, 144 - top, left, right
    x = {"left": left, "right": right, "center": (left + right) / 2}[ha]
    y = {"top": top, "bottom": bottom, "center": (top + bottom) / 2}[va]
    assert (x, y) == pytest.approx((72, 72), abs=0.15)


def test_annotation_redraw_dpi_and_font_change_without_drift():
    fig = Figure(figsize=(2, 2))
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    artist = ax.annotate(
        "0.61",
        (0.5, 0.5),
        xytext=(4, -3),
        textcoords="offset points",
        ha="left",
        va="top",
        family="DejaVu Sans",
    )
    for dpi, size in [(144, 8), (288, 14), (144, 8)]:
        fig.set_dpi(dpi)
        artist.set_fontsize(size)
        align_figure_text(fig)
        # Match Figure.savefig's unhinted raster export at every DPI.
        with mpl.rc_context({"text.hinting": "none"}):
            canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba())[:, :, 0]
        assert painted_box(pixels, dpi / 72)[:2] == pytest.approx(
            (76, 75), abs=80 / dpi
        )
        assert artist.xy == (0.5, 0.5)
        assert artist.get_position() == (4, -3)


def test_new_ticks_use_ink_and_standalone_matplotlib_is_untouched():
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xticks([0])
    align_figure_text(fig)
    ax.set_xticks(np.arange(10))
    canvas.draw()
    label = ax.get_xticklabels()[-1]
    x, y = label.get_transform().transform(label.get_position())
    bounds = label.get_window_extent(canvas.get_renderer())
    assert ((bounds.x0 + bounds.x1) / 2, bounds.y1) == pytest.approx((x, y))
    assert type(Figure().text(0.5, 0.5, "Unchanged")) is Text


def test_baseline_and_explicit_indent_are_preserved():
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    label = fig.text(0.5, 0.5, "  abc", ha="left", va="baseline")
    renderer = canvas.get_renderer()
    # Layout measures the indent with hinting disabled, matching draw.
    with mpl.rc_context({"text.hinting": "none"}):
        advance = renderer.get_text_width_height_descent(
            "  ", label.get_fontproperties(), False
        )[0]
    align_figure_text(fig)
    bounds, rows, _ = label._get_layout(renderer)
    assert bounds.x0 == pytest.approx(advance)
    assert (rows[0][2][1] if len(rows[0]) == 3 else rows[0][3]) == pytest.approx(0)


def test_editable_svg_preserves_anchor_and_corrects_right_bearing():
    fig = Figure(figsize=(2, 2))
    fig.text(0.5, 0.5, "Tj", ha="right", va="top", fontsize=12, family="DejaVu Sans")
    align_figure_text(fig)
    svg = BytesIO()
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg, format="svg")
    root = ElementTree.fromstring(svg.getvalue())
    group = root.find(".//{*}text/..")
    text = group.find("{*}text")
    assert text.text == "Tj"
    assert "text-anchor: end" in text.attrib["style"]
    assert float(text.attrib["x"]) == pytest.approx(72)
    dx = float(re.match(r"translate\(([^ ]+)", group.attrib["transform"])[1])
    assert dx == pytest.approx(1.125, abs=0.04)
