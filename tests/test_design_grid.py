"""Column underlay for ``jplot --design``.

The grid is independent of the debug dimension overlay. Paper spans share
one column and one gutter; pie, web and forest keep the columns they solved.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from jarvisplot.Figure.design_grid import (
    columns_for_width,
    draw_design_grid,
    gutter_columns,
    resolve_grid,
    span_columns,
)
from jarvisplot.Figure.design_runtime import draw_design_reference


class _Canvas:
    def __init__(self, width_mm, height_mm):
        self.width_mm = width_mm
        self.height_mm = height_mm

    def get_size_inches(self):
        return (self.width_mm / 25.4, self.height_mm / 25.4)


def _figure(**extra):
    canvas = extra.pop("canvas", _Canvas(83.0, 70.0))
    base = {"fig": canvas, "_style_family": "a4paper_2x1", "_geometry": {}}
    base.update(extra)
    return SimpleNamespace(**base)


def test_span_names_map_onto_the_twelve_column_page():
    assert span_columns("a4paper_1x1") == 12
    assert span_columns("gambit_2x1") == 6
    assert span_columns("web3x1") == 4
    assert span_columns("a4paper_4x1") == 3
    assert span_columns("web6x1") == 2
    assert span_columns("forest") is None
    assert span_columns("pie") is None


def test_ideal_page_widths_keep_the_column_and_gutter():
    bands, width = gutter_columns(170.0, 12, 13.25, 1.0)
    assert width == pytest.approx(13.25)
    assert bands[0] == pytest.approx((0.0, 13.25 / 170))
    assert bands[1][0] == pytest.approx(14.25 / 170)
    assert bands[-1][1] == pytest.approx(1.0)

    half, half_width = gutter_columns(84.5, 6, 13.25, 1.0)
    assert half_width == pytest.approx(13.25)
    assert len(half) == 6
    assert half[-1][1] == pytest.approx(1.0)

    quarter, quarter_width = gutter_columns(41.75, 3, 13.25, 1.0)
    assert quarter_width == pytest.approx(13.25)
    assert len(quarter) == 3


def test_a_non_ideal_canvas_keeps_the_ratio_and_meets_the_edge():
    bands, width = gutter_columns(83.82, 6, 13.25, 1.0)
    assert len(bands) == 6
    assert bands[0][0] == pytest.approx(0.0)
    assert bands[-1][1] == pytest.approx(1.0)
    column = bands[0][1] - bands[0][0]
    gutter = bands[1][0] - bands[0][1]
    assert column / gutter == pytest.approx(13.25 / 1.0)
    assert width / 83.82 == pytest.approx(column)


def test_family_wins_over_the_measured_width():
    # A 4x1 card that is still the old 2x1 canvas shows three columns.
    figure = _figure(canvas=_Canvas(83.82, 69.85), _style_family="a4paper_4x1")
    bands, _pitch = resolve_grid(figure)
    assert len(bands) == 3
    assert columns_for_width(83.82) == 6


def test_web_span_uses_its_track_and_gap():
    css_width = 2 * 100 + 20
    width_mm = css_width / 96 * 25.4
    figure = _figure(
        canvas=_Canvas(width_mm, width_mm),
        _style_family="web2x1",
        _geometry={"columns": 2, "column_gap_px": 20, "track_width_px": 100},
    )
    bands, _pitch = resolve_grid(figure)
    assert len(bands) == 2
    assert bands[0] == pytest.approx((0.0, 100 / css_width))
    assert bands[1][0] == pytest.approx(120 / css_width)
    assert bands[1][1] == pytest.approx(1.0)


def test_swiss_pie_uses_its_margin_and_twelve_equal_columns():
    figure = _figure(
        canvas=_Canvas(82.5, 82.5),
        _style_family="pie",
        _geometry={"grid_columns": 12, "margin_mm": 2},
    )
    bands, pitch = resolve_grid(figure)
    assert len(bands) == 12
    assert bands[0][0] == pytest.approx(2 / 82.5)
    assert bands[-1][1] == pytest.approx(80.5 / 82.5)
    assert pitch == pytest.approx((82.5 - 4) / 12 / 82.5)


def test_forest_uses_its_solved_lines():
    lines = [2 + index * 6.5 for index in range(13)]
    figure = _figure(
        canvas=_Canvas(82.5, 40),
        forest_layout={
            "width_mm": 82.5,
            "height_mm": 40,
            "geometry": {"grid_lines_mm": lines},
        },
    )
    bands, pitch = resolve_grid(figure)
    assert len(bands) == 12
    assert bands[0] == pytest.approx((lines[0] / 82.5, lines[1] / 82.5))
    assert pitch == pytest.approx(6.5 / 40)


def test_draw_is_idempotent_and_debug_does_not_draw_it():
    raw = plt.figure(figsize=(83 / 25.4, 70 / 25.4))
    wrapper = SimpleNamespace(
        fig=raw,
        axes={"ax": raw.add_axes([0.14, 0.16, 0.7, 0.7])},
        _style_family="a4paper_2x1",
        _geometry={},
        _debug_config={},
        logger=SimpleNamespace(debug=lambda *a, **k: None, warning=lambda *a, **k: None),
    )
    try:
        draw_design_reference(wrapper)
        assert all(ax.get_label() != "design-grid" for ax in raw.axes)
        draw_design_grid(wrapper)
        grid = raw.axes[-1]
        assert grid.get_label() == "design-grid"
        assert sum((line.get_gid() or "").startswith("design-line-v-") for line in grid.lines) == 12
        assert sum((line.get_gid() or "").startswith("design-band-") for line in grid.patches) == 6
        before = len(raw.axes)
        draw_design_grid(wrapper)
        assert len(raw.axes) == before
    finally:
        plt.close(raw)
