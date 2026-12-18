"""Publication cards exercise native YAML axes and physical Report PDF placement."""

import json
from pathlib import Path
import re
import shutil

import fitz
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pytest

from jarvisplot.core_assets import load_styles
from jarvisplot.Figure.figure import Figure
from jarvisplot.Figure.publication.cards import ROOT, compile_card, select_layout
from jarvisplot.Figure.publication.render import design
from jarvisplot.report.api import build_report
from jarvisplot.report.diagnostics import ReportFailure
from jarvisplot.report.resources import fixture_root
from jarvisplot.report.vector_source import VectorSource


def card(name):
    return json.loads((ROOT / "publication" / f"{name}.json").read_text())


@pytest.fixture
def make_figure(tmp_path):
    figures = []

    def make(variant="rect", frame=None, *, printing=False, recipe=None):
        fig = Figure()
        figures.append(fig)
        fig.logger = logger
        fig.jpstyles = load_styles(fig.load_path)
        if recipe is not None:
            fig.jpstyles["publication_2x1"][variant] = recipe
        fig.print = printing
        fig.config = {"output": {"dir": str(tmp_path), "formats": ["pdf"], "dpi": 144}}
        assert fig.from_dict(
            {
                "name": "test",
                "style": ["publication_2x1", variant],
                "frame": frame or {},
                "layers": [],
            }
        ), fig._setup_error
        return fig

    yield make
    for fig in figures:
        plt.close(fig.fig)


@pytest.mark.parametrize(
    "name",
    [
        "rect",
        "rectRatio",
        "rectcmap",
        "rectMarginal",
        "rect_5x1",
        "dynesty_runplot",
        "Ternary",
        "TernaryCmap",
    ],
)
def test_compiled_grid(name):
    spec = card(name)
    plan = compile_card(spec)["Geometry"]["publication"]
    assert plan["width"] == 255
    heights = {
        "rectRatio": 228,
        "rectMarginal": 228,
        "rect_5x1": 327,
        "dynesty_runplot": 327,
    }
    assert plan["height"] == heights.get(name, 195)
    assert plan["grid"] == [40, 30, 5, 3]
    assert "Frame" not in spec
    assert plan["axes"]["axlogo"]["cid"] == "IC01"
    if "axc" in plan["axes"]:
        cb = plan["axes"]["axc"]
        assert cb["rect"][2] * plan["width"] == pytest.approx(8)
        assert "horizontal_axes" not in plan
        assert "horizontal_variant" not in plan
        assert "bar_horizontal" not in plan.get("groups", {})
    if "axtri" in plan["axes"]:
        x, y, w, h = plan["axes"]["axtri"]["rect"]
        assert h * 195 == pytest.approx(w * 255 * np.sqrt(3) / 2)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"x": "C0.9"}, "address"),
        ({"w": "5C8"}, "span"),
        ({"axis": "axc"}, "binding"),
        ({"y": "R1.3"}, "overlaps"),
        ({"y": "R6.3"}, "exceeds"),
        ({"share_x": "axr"}, "cyclic"),
        ({"share_x": "missing"}, "align"),
        ({"heigth": 1}, "unknown fields"),
    ],
)
def test_bad_card_does_not_compile(change, reason):
    recipe = card("rectRatio")
    recipe["Publication"]["components"]["AX01"].update(change)
    with pytest.raises(ValueError, match=reason):
        compile_card(recipe)


def test_local_sides_labels_and_physical_ticks(make_figure):
    fig = make_figure(
        frame={
            "ax": {
                "xlim": [1, 100],
                "xscale": "log",
                "labels": {"x": "Time", "xunit": "s"},
                "sides": {
                    "top": {
                        "frame": {"visible": False},
                        "major": {"positions": [10], "direction": "inout", "length": 4},
                        "minor": {"visible": False},
                    },
                    "bottom": {
                        "major": {"positions": [1, 10, 100]},
                        "labels": {"text": ["a", "b", "c"]},
                        "minor": {"positions": [3]},
                        "minor_labels": {"visible": True, "text": ["m"]},
                    },
                },
                "annotations": [
                    {
                        "cid": "AN01",
                        "text": "A",
                        "xy": [0.35, 0.6],
                        "xytext": [0.25, 0.75],
                        "textcoords": "axes fraction",
                        "arrowprops": {"arrowstyle": "->"},
                    }
                ],
            }
        }
    )
    fig.render()
    ax = fig.axes["ax"].ax
    assert ax.get_xlabel() == "Time [s]"
    assert not ax.spines["top"].get_visible() and ax.spines["bottom"].get_visible()
    assert [t.get_text() for t in ax.texts if "bottom" in str(t.get_gid())] == [
        "a",
        "b",
        "c",
        "m",
    ]
    assert any(t.get_gid() == "AN01" for t in ax.texts)
    (tick,) = [t for t in ax.lines if t.get_gid() == "AX01.top.major"]
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        xy = tick.get_transform().transform(tick.get_xydata())
        assert xy[:, 0] == pytest.approx([ax.bbox.x0 + ax.bbox.width / 2] * 2)
        assert (xy[:, 1] - ax.bbox.y1) * 72 / dpi == pytest.approx([-2, 2])


def test_ratio_matches_rect_and_adds_one_row(make_figure):
    from jarvisplot.Figure.publication.guides import report_guides

    base = compile_card(card("rect"))["Geometry"]["publication"]["components"]
    fig = make_figure(
        "rectRatio",
        {
            "ax": {
                "xlim": [0, 10],
                "ylim": [0, 2.7],
                "title": "Comparison",
                "labels": {"y": "Main"},
            },
            "axr": {"ylim": [0.85, 1.15], "labels": {"y": "Ratio", "x": "Time"}},
        },
    )
    fig.render()
    plan = fig._geometry["publication"]
    layout = plan["components"]
    for cid in ("FT01", "AX01", "DT01", "YL01", "YT01", "YT02", "XT02"):
        assert layout[cid]["box"] == base[cid]["box"]
    for cid in ("XL01", "BR01", "IC01", "CR01"):
        before, after = base[cid]["box"], layout[cid]["box"]
        assert (after.x, after.y, after.w, after.h) == (
            before.x,
            before.y + 33,
            before.w,
            before.h,
        )
    panel = layout["RA01"]["box"]
    assert panel == layout["RD01"]["box"]
    assert (panel.x, panel.y, panel.w, panel.h) == (40, 165, 205, 33)
    assert panel.bottom == layout["XT01"]["box"].y == 198
    assert layout["RL01"]["spec"]["settings"] == base["YL01"]["spec"]["settings"]
    assert layout["RT01"]["spec"]["labels"] == base["YT01"]["spec"]["labels"]
    assert not fig._publication_edges["ax", "bottom"][1]
    assert fig._publication_edges["axr", "bottom"][1]
    for axis, cid in [
        (fig.axes["ax"].ax.yaxis, "YL01"),
        (fig.axes["axr"].ax.yaxis, "RL01"),
        (fig.axes["axr"].ax.xaxis, "XL01"),
    ]:
        box = layout[cid]["box"]
        assert axis.label.get_fontsize() == 12
        assert axis.label.get_position() == pytest.approx(
            ((box.x + box.w / 2) / 255, 1 - (box.y + box.h / 2) / 228)
        )
    with report_guides(fig, "grid") as records:
        assert records["RL01"]["allocation"] == ["C0.0", "R5.0", "0C4", "1R0G"]
        assert records["RN01"]["tick_owner"] == "RT01"


def test_ratio_accepts_shared_title_on_main_axes(make_figure):
    fig = make_figure("rectRatio", {"ax": {"xlim": [0, 10], "labels": {"x": "Time"}}})
    fig.render()
    slot = fig._geometry["publication"]["components"]["XL01"]["box"]
    label = fig.axes["ax"].ax.xaxis.label
    assert label.get_position() == pytest.approx(
        ((slot.x + slot.w / 2) / 255, 1 - (slot.y + slot.h / 2) / 228)
    )


def test_ratio_shared_x_uses_owner_ticks_and_local_artists(make_figure):
    positions = [0, 3, 7, 10]
    labels = list("ABCD")
    fig = make_figure(
        "rectRatio",
        {
            "ax": {
                "xlim": [0, 10],
                "ticks": {"x": {"positions": positions, "labels": labels}},
                "sides": {
                    "bottom": {
                        "minor": {"positions": [1, 5, 9]},
                        "minor_labels": {"format": ".1f"},
                    }
                },
            },
            "axr": {
                "ylim": [0.85, 1.15],
                "sides": {
                    "bottom": {
                        "major": {"length": 2, "stroke": 0.35},
                        "labels": {"size": 4},
                        "minor_labels": {"visible": True},
                    }
                },
            },
        },
    )
    fig.render()
    main, ratio = fig.axes["ax"].ax, fig.axes["axr"].ax
    assert main.get_shared_x_axes().joined(main, ratio)
    assert not main.get_shared_y_axes().joined(main, ratio)
    np.testing.assert_array_equal(ratio.get_xticks(), positions)
    assert not fig._publication_edges["ax", "bottom"][1]
    artists = fig._publication_edges["axr", "bottom"][1]
    assert [(a.xy[0], a.get_text()) for a in artists] == [
        *zip(positions, labels),
        (1, "1.0"),
        (5, "5.0"),
        (9, "9.0"),
    ]
    assert all(a.get_fontsize() == 4 for a in artists[:4])
    marks = [line for line in ratio.lines if line.get_gid() == "RA01.bottom.major"]
    assert len(marks) == len(positions)
    for mark, pos in zip(marks, positions):
        assert mark.get_linewidth() == pytest.approx(0.35)
        assert abs(np.diff(mark.get_ydata())[0]) == pytest.approx(2)
        assert mark.get_transform().transform((0, 0))[0] == pytest.approx(
            main.transData.transform((pos, 0))[0]
        )


def test_marginal_panels_touch_and_colorbar_is_centered(make_figure):
    fig = make_figure(
        "rectMarginal",
        {
            "ax": {
                "xlim": [0, 10],
                "ylim": [0, 2.5],
                "labels": {"x": "Time", "y": "Amplitude"},
            },
            "axc": {"label": {"ylabel": "Score"}},
        },
    )
    fig.axes["axc"]._cb.update(used=True, vmin=0, vmax=1)
    fig.render()
    plan = fig._geometry["publication"]
    assert (plan["width"], plan["height"]) == (255, 228)
    layout = plan["components"]
    main, left, lower, bar = (
        layout[key]["box"] for key in ("AX01", "ML01", "MB01", "CB01")
    )
    assert (main.x, main.y, main.w, main.h) == (73, 20, 134, 142)
    assert left.right == main.x
    assert lower.y == main.bottom
    assert left.w == lower.h == 33
    assert lower.bottom == layout["XT01"]["box"].y == 195
    assert layout["XL01"]["box"].y - layout["XT01"]["box"].bottom == 3
    assert layout["XL01"]["box"].bottom == plan["height"]
    assert layout["FT01"]["box"].x == 48
    assert main.y == layout["FT01"]["box"].bottom
    assert bar.right == layout["CN01"]["box"].x == 215
    assert layout["CN01"]["box"].right == layout["CL01"]["box"].x == 235
    assert (left.y, left.h) == (main.y, main.h)
    assert (lower.x, lower.w) == (main.x, main.w)
    assert (bar.x, bar.y, bar.w, bar.h) == (207, 25, 8, 132)
    assert bar.x == main.right
    assert bar.y - main.y == main.bottom - bar.bottom == 5
    for cid in ("CN01", "CL01"):
        strip = layout[cid]["box"]
        assert (strip.y, strip.w, strip.h) == (bar.y, 20, bar.h)
    assert layout["CL01"]["box"].right == plan["width"]
    for name, box, cid in (
        ("ax", main, "DT01"),
        ("axl", left, "DT02"),
        ("axb", lower, "DT03"),
    ):
        assert layout[cid]["box"] == box
        assert set(plan["tick_components"][name]) == {"left", "right", "top", "bottom"}
        pos = fig.axes[name].get_position()
        assert (
            pos.x0 * 255,
            (1 - pos.y1) * 228,
            pos.width * 255,
            pos.height * 228,
        ) == pytest.approx((box.x, box.y, box.w, box.h))
    scale = fig.axes["axc"].get_position()
    assert (
        scale.x0 * 255,
        (1 - scale.y1) * 228,
        scale.width * 255,
        scale.height * 228,
    ) == pytest.approx((bar.x, bar.y, bar.w, bar.h))
    for axis, cid in (
        (fig.axes["ax"].ax.xaxis, "XL01"),
        (fig.axes["ax"].ax.yaxis, "YL01"),
    ):
        title = layout[cid]["box"]
        assert axis.label.get_position() == pytest.approx(
            ((title.x + title.w / 2) / 255, 1 - (title.y + title.h / 2) / 228)
        )


def test_marginal_shared_dimensions_match_corresponding_edges(make_figure):
    fig = make_figure(
        "rectMarginal",
        {
            "ax": {
                "xlim": [0, 10],
                "ylim": [0, 10],
                "ticks": {
                    "x": {"positions": [0, 3, 10], "format": ".1f"},
                    "y": {"pos": [0, 1, 9, 10], "labs": list("LMNP")},
                },
                "sides": {
                    "left": {
                        "major": {"positions": [2, 8]},
                        "minor": {"positions": [3, 5, 7]},
                        "labels": {"text": ["low", "high"]},
                    }
                },
            }
        },
    )
    fig.render()
    main, left, bottom = (fig.axes[key].ax for key in ("ax", "axl", "axb"))
    assert main.get_shared_y_axes().joined(main, left)
    assert main.get_shared_x_axes().joined(main, bottom)
    np.testing.assert_array_equal(left.get_yticks(), [0, 1, 9, 10])
    assert left.yaxis.get_major_formatter().format_ticks(left.get_yticks()) == list(
        "LMNP"
    )
    assert [
        (a.xy[1], a.get_text()) for a in fig._publication_edges["axl", "left"][1]
    ] == [(2, "low"), (8, "high")]
    assert [a.get_text() for a in fig._publication_edges["axb", "bottom"][1]] == [
        "0.0",
        "3.0",
        "10.0",
    ]


def test_shared_y_log_major_and_minor_ticks(make_figure):
    fig = make_figure("rectMarginal", {"ax": {"yscale": "log", "ylim": [1, 100]}})
    fig.render()
    main, left = fig.axes["ax"].ax, fig.axes["axl"].ax
    assert left.get_yscale() == "log"
    assert left.get_ylim() == pytest.approx((1, 100))
    for minor in (False, True):
        ticks = main.get_yticks(minor=minor)
        assert len(ticks)
        np.testing.assert_array_equal(left.get_yticks(minor=minor), ticks)
        np.testing.assert_allclose(
            left.get_yaxis_transform().transform([(0, t) for t in ticks])[:, 1],
            main.get_yaxis_transform().transform([(0, t) for t in ticks])[:, 1],
        )


@pytest.mark.parametrize("variant", ["Ternary", "TernaryCmap"])
def test_ternary_title_centers_on_all_six_columns(make_figure, variant):
    fig = make_figure(variant, {"axtri": {"title": "Ternary composition"}})
    if "axc" in fig.axes:
        fig.axes["axc"]._cb.update(used=True, vmin=0, vmax=1)
    fig.render()
    fig.fig.canvas.draw()
    title = fig._axis_headings["axtri"]["title"]
    ink = title.get_window_extent(fig.fig.canvas.get_renderer())
    assert (ink.x0 + ink.x1) / 2 == pytest.approx(fig.fig.bbox.width / 2)


@pytest.mark.parametrize("variant", ["Ternary", "TernaryCmap"])
@pytest.mark.parametrize("direction, anchor", [("in", 1), ("out", 0), ("inout", 0.5)])
def test_ternary_ticks_follow_fraction_grid_at_sixty_degrees(
    make_figure, variant, direction, anchor
):
    fig = make_figure(variant, {"axtri": {"ticks": {"direction": direction}}})
    ax = fig.axes["axtri"].ax
    for side in ("bottom", "right", "left"):

        def segments(role):
            return [
                ax.transData.transform(line.get_xydata()) * 72 / fig.fig.dpi
                for line in ax.lines
                if line.get_gid() == f"TR01.{side}.{role}"
            ]

        start, end = segments("frame")[0]
        tangent = (end - start) / np.linalg.norm(end - start)
        a, b = segments("grid")[0]
        inward = (b - a) / np.linalg.norm(b - a)
        assert tangent @ inward == pytest.approx(0.5)
        for level, length, count in (("major", 3.5, 4), ("minor", 1.7, 15)):
            ticks = segments(level)
            assert len(ticks) == count
            for first, last in ticks:
                np.testing.assert_allclose(first - last, length * inward, atol=1e-9)
                point = first + anchor * (last - first)
                offset = point - start
                assert offset @ [-tangent[1], tangent[0]] == pytest.approx(0, abs=1e-9)
                assert 0 < offset @ tangent < np.linalg.norm(end - start)
        labels = [
            t.get_text() for t in ax.texts if t.get_gid() == f"TR01.{side}.labels"
        ]
        assert labels.count("0%") == labels.count("100%") == 1


def test_ternary_endpoint_labels_can_be_disabled_per_side(make_figure):
    recipe = card("Ternary")
    recipe["Publication"]["components"]["TN02"]["settings"]["endpoint_labels"] = False
    fig = make_figure("Ternary", recipe=recipe)
    ax = fig.axes["axtri"].ax
    for side in ("bottom", "right", "left"):
        values = [
            t.get_text() for t in ax.texts if t.get_gid() == f"TR01.{side}.labels"
        ]
        assert len(values) == (4 if side == "right" else 6)
        assert (
            len([line for line in ax.lines if line.get_gid() == f"TR01.{side}.major"])
            == 4
        )


def test_ternary_artwork_and_guides_share_edge_coordinates(make_figure):
    from jarvisplot.Figure.publication.guides import report_guides

    fig = make_figure("Ternary", {"axtri": {"title": "Mixture"}})
    fig.render()
    plan = fig._geometry["publication"]
    slots = plan["components"]
    ax = fig.axes["axtri"].ax
    assert len(slots) == 16
    assert slots["TR01"]["box"] == slots["DT01"]["box"]
    assert ax.get_position().width * 255 == pytest.approx(169)
    assert ax.get_position().height * 195 == pytest.approx(169 * np.sqrt(3) / 2)
    for n, (side, angle) in enumerate([("bottom", 0), ("right", -60), ("left", 60)], 1):
        edge = slots[f"TE0{n}"]["frame"]
        assert edge.angle == angle
        line = next(mark for mark in ax.lines if mark.get_gid() == f"TR01.{side}.frame")
        points = line.get_xydata() * [169, 169 * np.sqrt(3) / 2]
        assert np.linalg.norm(points[1] - points[0]) == pytest.approx(169)
        title = next(t for t in ax.texts if t.get_gid() == f"TR01.{side}.title")
        assert title.get_rotation() == pytest.approx(angle % 360)
        assert title.get_position() == pytest.approx(edge.axes_point(84.5, 20))
        values = [t for t in ax.texts if t.get_gid() == f"TR01.{side}.labels"]
        assert [v.get_text() for v in values] == [
            "0%",
            "20%",
            "40%",
            "60%",
            "80%",
            "100%",
        ]
        for i, label in enumerate(values[1:-1], 1):
            assert label.get_rotation() == pytest.approx(angle % 360)
            assert label.get_position() == pytest.approx(
                edge.axes_point(i * 169 / 5, 5)
            )

    for view in ("layout", "grid"):
        with report_guides(fig, view):
            patches = {p.get_gid(): p for p in fig.fig.axes[-1].patches}
            for prefix in ("TL", "TN"):
                for n in (1, 2, 3):
                    cid = f"{prefix}0{n}"
                    slot = slots[cid]
                    frame = slot["frame"]
                    name = ".slot" if view == "layout" else ".allocation"
                    vertices = patches[cid + name].get_xy()[:4]
                    np.testing.assert_allclose(vertices, frame.corners(slot["box"]))
                    if view == "grid":
                        for layer in (".ink", ".content"):
                            shape = patches[cid + layer].get_xy()
                            x, y = frame.local(*shape.T)
                            assert x[1] > x[0] and y[2] > y[1]
                            assert y[0] == pytest.approx(y[1])
                            assert x[1] == pytest.approx(x[2])


def test_ternary_cmap_translates_the_triangle_and_uses_marginal_scale(make_figure):
    plain = compile_card(card("Ternary"))["Geometry"]["publication"]
    marginal = compile_card(card("rectMarginal"))["Geometry"]["publication"]
    fig = make_figure("TernaryCmap", {"axc": {"label": {"ylabel": "Score"}}})
    scale = fig.axes["axc"]
    scale._cb.update(used=True, vmin=0, vmax=1)
    fig.render()
    plan = fig._geometry["publication"]
    slots = plan["components"]
    tri = slots["TR01"]["box"]
    assert (tri.x, tri.y, tri.w, tri.h) == (20, 15, 172, 150)
    assert tri == slots["DT01"]["box"]
    assert len(slots) == 19
    bar = slots["CB01"]["box"]
    assert (bar.x, bar.y, bar.w, bar.h) == (207, 25, 8, 132)
    for key in ("CB01", "CN01", "CL01"):
        assert slots[key]["box"] == marginal["components"][key]["box"]
    # The two canvases differ in height. Compare the rendered bar in points.
    bounds = scale.get_position()
    assert (
        bounds.x0 * 255,
        (1 - bounds.y1) * 195,
        bounds.width * 255,
        bounds.height * 195,
    ) == pytest.approx((bar.x, bar.y, bar.w, bar.h))
    assert scale.yaxis.label.get_fontsize() == 12
    assert all(label.get_fontsize() == 6 for label in scale.get_yticklabels())
    old = plain["axes"]["axtri"]["rect"]
    assert fig.axes["axtri"].ax.get_position().bounds == pytest.approx(
        [old[0] - 21.5 / 255, *old[1:]]
    )
    for i in range(1, 4):
        edge = slots[f"TE0{i}"]
        assert edge["box"].w == 169


@pytest.mark.parametrize("variant", ["Ternary", "TernaryCmap"])
@pytest.mark.parametrize("side, length", [("4C0", 169), ("3C6", 159)])
def test_ternary_bands_follow_both_axis_endpoints(variant, side, length):
    recipe = card(variant)
    recipe["Publication"]["components"]["TR01"]["side"] = side
    slots = compile_card(recipe)["Geometry"]["publication"]["components"]
    for i in (1, 2, 3):
        axis = slots[f"TE0{i}"]
        assert axis["box"].w == pytest.approx(length)
        for prefix, offset, depth in (("TN", 0, 10), ("TL", 10, 20)):
            band = slots[f"{prefix}0{i}"]
            box = band["box"]
            assert (box.x, box.y, box.w, box.h) == (0, offset, length, depth)
            start, end, *_ = band["frame"].corners(box)
            np.testing.assert_allclose(start, axis["frame"].point(0, offset))
            np.testing.assert_allclose(end, axis["frame"].point(length, offset))


def test_ternary_cmap_rejects_oversized_local_side():
    recipe = card("TernaryCmap")
    recipe["Publication"]["components"]["TR01"]["side"] = "4C1"
    with pytest.raises(ValueError, match="triangle side exceeds"):
        compile_card(recipe)


def test_ternary_local_edits_move_only_the_selected_edge(make_figure):
    recipe = card("Ternary")
    components = recipe["Publication"]["components"]
    components["TE02"]["settings"] = {"linewidth": 0.9}
    components["TL02"].update(x=10, y=3, w="2C0")
    components["TN02"]["settings"]["size"] = 5
    fig = make_figure("Ternary", recipe=recipe)
    fig.render()
    slots = fig._geometry["publication"]["components"]
    ax = fig.axes["axtri"].ax
    texts = {t.get_gid(): t for t in ax.texts}
    lines = {mark.get_gid(): mark for mark in ax.lines}
    assert lines["TR01.right.frame"].get_linewidth() == 0.9
    assert texts["TR01.right.labels"].get_fontsize() == 5
    assert texts["TR01.left.labels"].get_fontsize() == 6
    for n, side, x, y in [(2, "right", 91, 26.5), (3, "left", 84.5, 20)]:
        slot = slots[f"TL0{n}"]
        assert texts[f"TR01.{side}.title"].get_position() == pytest.approx(
            slot["frame"].axes_point(x, y)
        )


@pytest.mark.parametrize(
    "key, changes, reason",
    [
        ("TE02", {"side": "left"}, "duplicate triangle side"),
        ("TL02", {"x": -1, "w": "2C0"}, "non-negative"),
        ("TL02", {"x": 1}, "full-edge bands require x=0"),
        ("TN02", {"w": "4C2"}, "extends past"),
        ("TL01", {"y": 5}, "outside the canvas"),
    ],
)
def test_ternary_rejects_invalid_edge_geometry(key, changes, reason):
    recipe = card("Ternary")
    recipe["Publication"]["components"][key].update(changes)
    with pytest.raises(ValueError, match=reason):
        compile_card(recipe)


def test_five_panels_use_matching_frames_and_one_shared_x_scale(make_figure):
    names = ["Fundamental", "Second", "Third", "Fourth", "Fifth"]
    frame = {f"ax{i}": {"labels": {"y": name}} for i, name in enumerate(names)}
    frame["ax0"].update(
        title="Five harmonics",
        xlim=[0, 10],
        ticks={"x": {"positions": [0, 3, 7, 10], "labels": list("ABCD")}},
    )
    frame["ax4"]["labels"]["x"] = "Time (s)"
    fig = make_figure("rect_5x1", frame)
    fig.render()
    plan = fig._geometry["publication"]
    slots = plan["components"]
    assert len(slots) == 41
    title = slots["FT01"]["box"]
    assert (title.x, title.y, title.h) == (48, 0, 15)
    assert slots["BR01"]["box"].y == 307
    assert slots["XT01"]["box"].y == 297
    assert slots["XL01"]["box"].bottom == 327
    top = title.bottom
    for i, height in enumerate((56, 58, 56, 56, 56)):
        name = f"ax{i}"
        key = f"{i + 1:02d}"
        panel = slots["AX" + key]["box"]
        assert (panel.x, panel.y, panel.w, panel.h) == (40, top, 205, height)
        top = panel.bottom
        assert panel == slots["DT" + key]["box"]
        axis = fig.axes[name].ax
        assert axis.get_position().bounds == pytest.approx(
            (40 / 255, 1 - panel.bottom / 327, 205 / 255, height / 327)
        )
        assert axis.yaxis.label.get_fontsize() == 10
        assert axis.yaxis.label.get_position() == pytest.approx(
            (10 / 255, 1 - (panel.y + panel.h / 2) / 327)
        )
        assert set(plan["tick_components"][name]) == {"bottom", "top", "left", "right"}
        assert [
            text.get_text() for text in fig._publication_edges[name, "bottom"][1]
        ] == (list("ABCD") if i == 4 else [])
        assert not fig._publication_edges[name, "top"][1]
        np.testing.assert_array_equal(axis.get_xticks(), [0, 3, 7, 10])
    assert top == slots["XT01"]["box"].y
    assert slots["AX02"]["box"].bottom == slots["AX03"]["box"].y == 129
    assert slots["XT05"]["position"] == slots["XT06"]["position"] == "C0.8  R3.6"


def test_dynesty_matches_five_panel_geometry_with_evidence_summary():
    def boxes(name):
        plan = compile_card(card(name))["Geometry"]["publication"]
        return {cid: item["box"] for cid, item in plan["components"].items()}

    diagnostics = boxes("dynesty_runplot")
    evidence = diagnostics.pop("AN01")
    assert diagnostics == boxes("rect_5x1")
    panel = diagnostics["AX04"]
    assert panel.x <= evidence.x < evidence.right <= panel.right
    assert panel.y <= evidence.y < evidence.bottom <= panel.bottom


def test_dynesty_axis_titles_fit_their_component_boxes(make_figure):
    fig = make_figure("dynesty_runplot")
    fig.render()
    fig.fig.canvas.draw()
    renderer = fig.fig.canvas.get_renderer()
    slots = fig._geometry["publication"]["components"]
    expected = [
        r"$N_{\mathrm{live}}$",
        "Likelihood",
        "Weight PDF",
        "Evidence",
        "Iters",
    ]
    for i, text in enumerate(expected):
        ax = fig.axes[f"ax{i}"].ax
        assert ax.get_xlabel() == (r"$-\ln X$" if i == 4 else "")
        label = ax.yaxis.label
        assert label.get_text() == text
        assert label.get_fontsize() == (11 if i == 2 else 12)
        box = slots[f"YL{i+1:02d}"]["box"]
        ink = label.get_window_extent(renderer).transformed(fig.fig.transFigure.inverted())
        assert (ink.x0 + ink.x1) * 255 / 2 == pytest.approx(box.x + box.w / 2)
        assert (1 - (ink.y0 + ink.y1) / 2) * 327 == pytest.approx(box.y + box.h / 2)
        assert ink.height * 327 <= box.h
        assert ink.width * 255 <= box.w
    xlabel = fig.axes["ax4"].ax.xaxis.label
    ink = xlabel.get_window_extent(renderer).transformed(fig.fig.transFigure.inverted())
    assert ink.x1 * 255 == pytest.approx(slots["XL01"]["box"].right)


@pytest.mark.parametrize("owner", ["ax0", "ax4"])
def test_dynesty_yaml_replaces_default_shared_title(make_figure, owner):
    fig = make_figure("dynesty_runplot", {owner: {"labels": {"x": "Volume", "y": "Y"}}})
    fig.render()
    assert fig.axes[owner].ax.get_ylabel() == "Y"
    assert [fig.axes[f"ax{i}"].ax.get_xlabel() for i in range(5)] == [
        "Volume" if f"ax{i}" == owner else "" for i in range(5)
    ]


def test_shared_x_chain_resolves_root_in_any_card_order(make_figure):
    recipe = card("rect_5x1")
    recipe["Publication"]["components"]["AX03"]["share_x"] = "ax4"
    ticks = [0, 3, 7, 10]
    fig = make_figure(
        "rect_5x1",
        {
            "ax0": {"xlim": [0, 10], "ticks": {"x": {"positions": ticks}}},
            "ax2": {"ticks": {"x": {"pos": ticks}}},
        },
        recipe=recipe,
    )
    fig.render()
    for i in range(5):
        np.testing.assert_array_equal(fig.axes[f"ax{i}"].ax.get_xticks(), ticks)


@pytest.mark.parametrize(
    ("variant", "name", "override", "field"),
    [
        ("rectRatio", "axr", {"ticks": {"x": {"pos": [0, 5]}}}, "ticks.x.positions"),
        (
            "rectRatio",
            "axr",
            {"ticks": {"x": {"labels": ["a", "b"]}}},
            "ticks.x.labels",
        ),
        (
            "rectRatio",
            "axr",
            {"sides": {"bottom": {"minor": {"positions": [1, 5]}}}},
            "sides.bottom.minor.positions",
        ),
        ("rectMarginal", "axl", {"ticks": {"y": {"format": ".2f"}}}, "ticks.y.format"),
    ],
)
def test_shared_ticks_reject_conflicting_values(
    make_figure, variant, name, override, field
):
    fig = make_figure(
        variant,
        {
            "ax": {
                "xlim": [0, 10],
                "ticks": {
                    "x": {"positions": [0, 10], "labels": ["A", "B"]},
                    "y": {"format": ".1f"},
                },
            },
            name: override,
        },
    )
    with pytest.raises(
        ValueError,
        match=re.escape(f"frame.{name}.{field} conflicts with shared axis ax"),
    ):
        fig.render()


def test_ratio_limits_and_design_mode(make_figure):
    fig = make_figure("rectRatio", {"ax": {"xlim": [-5, 5]}}, printing=True)
    fig.render()
    assert "axlogo" not in fig.axes
    assert fig.axes["axr"].get_xlim() == (-5, 5)
    before = fig.axes["axr"].get_position().bounds
    design(fig)
    assert {"AX01", "RA01"} <= {
        cid for t in fig.fig.axes[-1].texts for cid in t.get_text().split()
    }
    assert fig.axes["axr"].get_position().bounds == before
    design(fig)
    assert len([a for a in fig.fig.axes if a.get_label() == "publication-guides"]) == 1


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        ({"ax": {"xlim": [0, 1]}, "axr": {"xlim": [2, 4]}}, "conflicts"),
        (
            {"ax": {"sides": {"top": {"major": {"direction": "out", "length": 6}}}}},
            "exceed named band",
        ),
        (
            {
                "ax": {
                    "sides": {"bottom": {"major": {"direction": "out", "length": 2}}}
                },
                "axr": {"sides": {"top": {"major": {"direction": "out", "length": 2}}}},
            },
            "exceed their gap",
        ),
        (
            {"ax": {"sides": {"right": {"major": {"positions": [1, 1]}}}}},
            "unique finite",
        ),
        (
            {"ax": {"sides": {"right": {"major": {"direction": "inside"}}}}},
            "invalid direction",
        ),
        (
            {
                "ax": {
                    "annotations": [
                        {"cid": "AN01", "text": "one", "xy": [0.5, 0.5]},
                        {"cid": "AN02", "text": "two", "xy": [0.5, 0.5]},
                    ]
                }
            },
            "ink collision",
        ),
    ],
)
def test_reject_bad_overrides(make_figure, frame, reason):
    fig = make_figure("rectRatio", frame)
    with pytest.raises(ValueError, match=reason):
        fig.render()


def source_pdf(width=255, pages=1, rotation=0):
    with fitz.open() as doc:
        for _ in range(pages):
            page = doc.new_page(width=width, height=195)
            page.insert_text((12, 25), "Vector proof")
            page.set_rotation(rotation)
        return doc.tobytes()


@pytest.mark.parametrize(
    "data",
    [b"not a PDF", source_pdf(254), source_pdf(pages=2), source_pdf(rotation=90)],
)
def test_pdf_source_rejects_invalid_page(tmp_path, data):
    with pytest.raises(ReportFailure):
        VectorSource(tmp_path / "source.pdf", data).operations(255, 195, None, "grid")


def test_vector_source_keeps_print_dimensions(tmp_path):
    folder = tmp_path / "cards"
    shutil.copytree(fixture_root(), folder)
    path = folder / "rectRatio" / "report.json"
    raw = json.loads(path.read_text())
    raw["blocks"] = raw["blocks"][:4]
    (path.parent / "src.pdf").write_bytes(source_pdf())
    for source in raw["sources"].values():
        source.update(kind="publication_pdf", card="src.pdf")
    path.write_text(json.dumps(raw))
    out = tmp_path / "proof"
    build_report(path, out, both=True)
    for mode in ("Print", "Design"):
        with fitz.open(out / f"JarvisPLOT-Flow-{mode}.pdf") as book:
            assert len(book[0].search_for("Vector proof")) == 2
            forms = [
                fitz.Rect(f[3])
                for f in book[0].get_xobjects()
                if f[1].startswith("fzFrm")
            ]
            assert len(forms) == 2
            for rect in forms:
                assert (rect.width, rect.height) == pytest.approx((255, 195))
    assert (out / "figures/FG01.png").exists()


def test_rectcmap_keeps_rect_frame_and_one_cell_gap(make_figure):
    from jarvisplot.Figure.publication.guides import report_guides

    base = compile_card(card("rect"))["Geometry"]["publication"]["components"]
    fig = make_figure(
        "rectcmap",
        {
            "ax": {
                "xlim": [0, 10],
                "ylim": [0, 2.5],
                "ticks": {"x": {"positions": [0, 2, 4, 6, 8, 10]}},
                "labels": {"x": "Time", "y": "Amplitude"},
            },
            "axc": {"label": {"ylabel": "Score"}},
        },
    )
    scale = fig.axes["axc"]
    scale._cb.update(used=True, vmin=0, vmax=1)
    fig.render()
    plan = fig._geometry["publication"]
    layout = plan["components"]
    for cid in ("FG01", "FT01", "BR01", "IC01", "CR01", "YT01", "YL01"):
        assert layout[cid]["box"] == base[cid]["box"]
    panel, bar, values, title = (
        layout[cid]["box"] for cid in ("AX01", "CB01", "CN01", "CL01")
    )
    assert panel == layout["DT01"]["box"]
    assert (panel.x, panel.w, bar.w, values.w, title.w) == (40, 162, 8, 20, 20)
    assert panel.right == 202
    assert bar.x - panel.right == 5
    assert layout["XL01"]["box"].w == panel.w
    assert bar.right == values.x == 215
    assert values.right == title.x == 235
    assert title.right == 255
    for box in (panel, bar, values, title):
        assert (box.y, box.h) == (15, 150)
    assert (
        scale.get_position().x0 - fig.axes["ax"].get_position().x1
    ) * 255 == pytest.approx(5)
    assert scale.get_position().width * 255 == pytest.approx(8)
    assert scale.yaxis.label.get_position() == pytest.approx((245 / 255, 1 - 90 / 195))
    assert scale.yaxis.label.get_fontsize() == 12
    assert all(label.get_fontsize() == 6 for label in scale.get_yticklabels())
    with report_guides(fig, "grid") as records:
        assert records["CB01"]["allocation"] == ["C4.7", "R0.3", "0C1G", "4R3G"]
        assert records["CN01"]["allocation"] == ["C5.0", "R0.3", "0C4", "4R3G"]
        assert records["CL01"]["allocation"] == ["C5.4", "R0.3", "0C4", "4R3G"]


@pytest.mark.parametrize("variant", ["rectcmap", "rectMarginal", "TernaryCmap"])
def test_horizontal_colorbar_uses_the_same_grid_for_report_and_axes(
    make_figure, variant
):
    fig = make_figure(
        variant,
        {
            "axc": {
                "orientation": "horizontal",
                "units": "eV",
                "label": {"ylabel": "Energy"},
                "extend": "both",
            }
        },
    )
    bundle = compile_card(card(variant + "Horizontal"))
    plan = bundle["Geometry"]["publication"]
    assert bundle["Frame"]["axc"]["orientation"] == "horizontal"
    selected = select_layout(plan, bundle["Frame"])
    assert selected["axc"]["h"] == "0R1"
    assert selected["axc"]["rect"][3] * 195 == pytest.approx(5)
    assert fig.frame["axc"]["label"]["xlabel"] == "Energy [eV]"
    for name, spec in selected.items():
        assert fig.frame["axes"][name]["rect"] == spec["rect"]
        assert fig._geometry["publication"]["axes"][name] == spec


def test_rectcmap_loads_only_the_requested_card(monkeypatch, tmp_path):
    from jarvisplot.Figure.publication import cards
    from jarvisplot.Figure.style_runtime import resolve_style_bundle_payload

    vertical = card("rectcmap")
    horizontal = card("rectcmapHorizontal")
    directory = tmp_path / "publication"
    directory.mkdir()
    shutil.copy(ROOT / "publication/components.json", directory)
    shutil.copytree(ROOT / "report", tmp_path / "report")
    path = directory / "rectcmapHorizontal.json"
    path.write_text("broken JSON")
    monkeypatch.setattr(cards, "ROOT", tmp_path)

    def load(orientation):
        return resolve_style_bundle_payload(
            {"publication_2x1": {"rectcmap": vertical}},
            ["publication_2x1", "rectcmap"],
            orientation=orientation,
        )[2]

    for orientation in (None, "vertical"):
        assert load(orientation)["Frame"]["axc"]["orientation"] == "vertical"
    horizontal["Publication"]["components"]["AX01"]["w"] = "4C6G"
    path.write_text(json.dumps(horizontal))
    with pytest.raises(ValueError, match="4C6G is not a valid span"):
        load("horizontal")
    vertical["Publication"]["components"]["AX01"]["w"] = "invalid"
    horizontal["Publication"]["components"]["AX01"]["w"] = "4C7"
    path.write_text(json.dumps(horizontal))
    assert load("horizontal")["Frame"]["axc"]["orientation"] == "horizontal"


def test_label_groups_visible_only_in_design(make_figure):
    fig = make_figure(
        frame={
            "ax": {
                "xlim": [0, 10],
                "title": "Signal",
                "labels": {"x": "Time", "y": "Signal"},
            }
        }
    )
    fig.render()
    assert not any(a.get_label() == "publication-guides" for a in fig.fig.axes)
    design(fig)
    tags = {cid for t in fig.fig.axes[-1].texts for cid in t.get_text().split()}
    assert {
        "FT01",
        "AX01",
        "XL01",
        "YL01",
        "XT01",
        "XT02",
        "YT01",
        "YT02",
        "IC01",
        "CR01",
    } <= tags
    assert not tags.intersection({"XG01", "YG01", "XN01", "YN01"})


def test_components_only_omits_layout_and_annotation_ids(make_figure):
    fig = make_figure(
        frame={
            "publication_guides": "components",
            "ax": {
                "xlim": [0, 10],
                "title": "Spectrum",
                "annotations": [{"cid": "AN01", "xy": [0.5, 0.5], "text": "Sample"}],
            },
        }
    )
    fig.render()
    position = fig.axes["ax"].get_position().bounds
    design(fig)
    overlay = fig.fig.axes[-1]
    assert not overlay.patches and not overlay.lines
    ids = {tag.get_text() for tag in overlay.texts}
    assert {"FT01", "AX01", "IC01", "CR01", "XN01", "YN01"} <= ids
    assert "AN01" not in ids
    assert fig.axes["ax"].get_position().bounds == position


def _check_ink_alignment_rows(page, proof):
    # Measure the dark letters separately from the red guides and blue shading.
    def ink(x, y, w, h):
        clip = fitz.Rect(x, y, x + w, y + h) + (proof.x0, proof.y0, proof.x0, proof.y0)
        pix = page.get_pixmap(matrix=fitz.Matrix(10, 10), clip=clip)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        rows, cols = np.nonzero(rgb[:, :, 0] < 100)
        return fitz.Rect(
            (pix.x + cols.min()) / 10 - proof.x0,
            (pix.y + rows.min()) / 10 - proof.y0,
            (pix.x + cols.max() + 1) / 10 - proof.x0,
            (pix.y + rows.max() + 1) / 10 - proof.y0,
        )

    native = ink(125, 35, 100, 50)
    aligned = ink(125, 103, 100, 50)
    assert native.y0 > 45 + 2
    assert (aligned.x0, aligned.y0) == pytest.approx((135, 113), abs=0.2)
    tick = ink(255, 103, 90, 50)
    assert ((tick.x0 + tick.x1) / 2, (tick.y0 + tick.y1) / 2) == pytest.approx(
        (300, 128), abs=0.2
    )
    top = ink(385, 108, 125, 19)
    bottom = ink(385, 127, 125, 22)
    assert (top.x1, top.y0, bottom.x1, bottom.y1) == pytest.approx(
        (500, 113, 500, 143), abs=0.2
    )


def test_report_cli_builds_the_json_component_reference(tmp_path, capsys, monkeypatch):
    from jarvisplot.client import main

    monkeypatch.setenv("JARVIS_HOME", str(tmp_path / "cache" / ".jarvis"))
    # The YAML renderer creates a data cache next to its input. Keep that
    # cache with the test outputs so the example tree stays read-only.
    examples = ROOT.parents[1] / "Example/publication"
    for name in ("components.json", "standard.yaml", "font-alignment.json"):
        shutil.copyfile(examples / name, tmp_path / name)
    report = tmp_path / "components.json"
    out = tmp_path / "report"
    assert main(["report", "build", str(report), "--out", str(out), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    pages = json.loads(report.read_text())["pages"]
    assert result["data"]["pages"] == len(pages) == 9
    assert [page["title"] for page in pages[:-1]] == [
        "rect",
        "rectRatio",
        "rectcmap",
        "rectMarginal",
        "Ternary",
        "TernaryCmap",
        "rect_5x1",
        "dynesty_runplot",
    ]
    assert all(
        source.get("orientation") != "horizontal"
        for source in json.loads(report.read_text())["sources"].values()
    )
    assert pages[-1]["title"] == "Fonts"
    with fitz.open(out / "JarvisPLOT-Flow-Print.pdf") as book:
        assert len(book) == len(pages)
        assert [item[1] for item in book.get_toc() if item[0] == 1] == [
            spec["title"] for spec in pages
        ]
        for index, page in enumerate(book, 1):
            title = pages[index - 1]["title"]
            folder = out / f"pages/{index:02d}"
            assert (folder / "figures/FG01.png").is_file()
            printed = page.get_text()
            assert "Jarvis-PLOT Design References" in printed
            assert "A4-Publication Grid" in printed
            assert f"{index:02d} / {len(pages):02d}" in printed
            forms = [
                fitz.Rect(obj[3]) * page.transformation_matrix
                for obj in page.get_xobjects()
                if obj[1].startswith("fzFrm")
            ]
            if index == len(pages):
                assert pages[-1]["blocks"][0] == {
                    "cid": "H101",
                    "type": "heading_1",
                    "text": "Fonts",
                }
                assert "Ink alignment" in printed
                assert len(forms) == 1
                proof = forms[0]
                assert (proof.width, proof.height) == pytest.approx(
                    (513, 162), abs=0.001
                )
                labels = page.get_text(clip=proof).splitlines()
                for sample in ("mass", "0.61", "Powered by", "Jarvis-HEP"):
                    assert labels.count(sample) == 2
                _check_ink_alignment_rows(page, proof)
                continue
            assert (folder / "figures/FG02.png").is_file()
            assert len(forms) == 2
            artwork, design_view = sorted(forms, key=lambda rect: rect.x0)
            for form in forms:
                assert (form.width, form.height) == pytest.approx(
                    (
                        255,
                        {
                            "rectRatio": 228,
                            "rectMarginal": 228,
                            "rect_5x1": 327,
                            "dynesty_runplot": 327,
                        }.get(title, 195),
                    ),
                    abs=0.001,
                )
            assert artwork.y0 == pytest.approx(design_view.y0)
            assert artwork.x1 < design_view.x0
            rows = (folder / "report.md").read_text()
            ids = re.findall(r"^\| ([A-Z]+\d+) \|", rows, re.M)
            assert {"FG01", "BR01", "IC01", "CR01", "DT01"} <= set(ids)
            assert len(ids) == len(set(ids))
            assert not re.findall(r"[A-Z]+\d{2}", page.get_text(clip=artwork))
            tags = re.findall(r"[A-Z]+\d{2}", page.get_text(clip=design_view))
            assert sorted(tags) == sorted(ids)
            if index == 1:
                assert (
                    "| AX01 | Main axes | C0.8  R0.3 | 4C6×4R3G | 205 × 150 |" in rows
                )
                assert (
                    "| LG01 | Legend | AX01 UR(0,0) 2G×2G | 1C4×0R4 | 66 × 26 |" in rows
                )
                assert "| GP01 | Group 1 | LG01 +(1G, 1G) | 1C4×0R4 | 60 × 20 |" in rows
                assert "| LI01 | Entry 1 | GP01 +(0, 0) | 1C4×0R2 | 60 × 10 |" in rows
                assert "| LI02 | Entry 2 | GP01 +(0, 2) | 1C4×0R2 | 60 × 10 |" in rows
                assert "| LS02 | Symbol | LI02 +(0, 0) | 0C4×0R2 | 20 × 10 |" in rows
                assert "| LT02 | Text | LI02 +(4, 0) | 1C0×0R2 | 40 × 10 |" in rows
                assert "| XT01 | X in | C0.8  R5.0 | 4C6×0R2 | 205 × 10 |" in rows
                assert "| YT02 | Y in only | C5.6  R0.3 | 0C0×4R3G | 0 × 150 |" in rows
                assert not {"XN01", "YN01", "XG01", "YG01"}.intersection(ids)
            if index == 2:
                assert {"RD01", "RL01", "RT01", "XT01", "YT01", "LT02", "LS02"} <= set(
                    ids
                )
                assert (
                    "| RA01 | Ratio axes | C0.8  R5.0 | 4C6×1R0G | 205 × 33 |" in rows
                )
                assert "| RT02 | Y in only | C5.6  R5.0 | 0C0×1R0G | 0 × 33 |" in rows
                assert (
                    "| AX01 | Main axes | C0.8  R0.3 | 4C6×4R3G | 205 × 150 |" in rows
                )
                assert "| LT02 | Text | LI02 +(4, 0) | 1C0×0R2 | 40 × 10 |" in rows
                assert re.search(r"LI01\s+LS01", page.get_text(clip=design_view))
            if title in ("Ternary", "TernaryCmap"):
                assert len(ids) == (16 if title == "Ternary" else 19)
                assert "| FT01 | Title | C0.0  R0.0 | 6C0×0R3 | 255 × 15 |" in rows
                assert "| TE02 | Right edge | TR01 / -60° | 4C0×0R0 | 169 × 0 |" in rows
                assert "| TN03 | Left ticks | TE03 +(0, 0) | 4C0×0R2 | 169 × 10 |" in rows
                assert "| TL03 | Left title | TE03 +(0, 2) | 4C0×0R4 | 169 × 20 |" in rows
            if title == "rectMarginal":
                assert "| FG01 | Canvas | C0.0  R0.0 | 6C0×7R0 | 255 × 228 |" in rows
                assert "| AX01 | Main axes | C1.6  R0.4 | 3C1×4R2 | 134 × 142 |" in rows
            if title in ("rect_5x1", "dynesty_runplot"):
                assert len(ids) == (42 if title == "dynesty_runplot" else 41)
                assert "| FG01 | Canvas | C0.0  R0.0 | 6C0×10R0 | 255 × 327 |" in rows
                for n, origin in enumerate(("R0.3", "R2.1", "R3.6", "R5.4", "R7.2"), 1):
                    span = ("1R4", "1R5", "1R4", "1R4", "1R4G")[n - 1]
                    height = 58 if n == 2 else 56
                    assert (
                        f"| AX{n:02d} | Panel {n} | C0.8  {origin} | 4C6×{span} | 205 × {height} |"
                        in rows
                    )
            if title == "dynesty_runplot":
                assert "| AN01 | Evidence | AX04 +(1, 5) |" in rows
            if title == "TernaryCmap":
                assert "| CB01 | Colorbar | C4.7  R0.5 | 0C1G×4R0 | 8 × 132 |" in rows
                assert "| CN01 | Bar values | C5.0  R0.5 | 0C4×4R0 | 20 × 132 |" in rows
                assert "| CL01 | Bar title | C5.4  R0.5 | 0C4×4R0 | 20 × 132 |" in rows
            if title == "rectcmap":
                assert "| CB01 | Colorbar | C4.7  R0.3 | 0C1G×4R3G | 8 × 150 |" in rows
                assert (
                    "| CN01 | Bar values | C5.0  R0.3 | 0C4×4R3G | 20 × 150 |" in rows
                )
                assert "| CL01 | Bar title | C5.4  R0.3 | 0C4×4R3G | 20 × 150 |" in rows
            assert "| CB01 | Colorbar | C0.7  R5.0 |" not in rows


def test_component_envelope_counts_gutters_and_partial_cells():
    from jarvisplot.Figure.publication.cards import _envelope

    assert _envelope(0, 40, 40, 5, 3, "C") == ("C0.0", "1C0")
    assert _envelope(40, 3, 40, 5, 3, "C") == ("C0.8", "0C0G")
    assert _envelope(43, 5, 40, 5, 3, "C") == ("C1.0", "0C1")
    assert _envelope(39.8, 4.3, 40, 5, 3, "C") == ("C0.7", "0C2")
    assert _envelope(24.9, 7, 30, 5, 3, "R") == ("R0.4", "0R2G")


def test_three_design_boxes_are_independent_of_label_placement(make_figure):
    fig = make_figure(
        frame={"ax": {"xlim": [0, 10], "labels": {"x": "Time", "y": "Flux"}}}
    )
    fig.render()
    label = fig.axes["ax"].xaxis.label
    before = label.get_position()
    fig.frame["publication_guides"] = "grid"
    records = design(fig)
    patches = {p.get_gid(): p for p in fig.fig.axes[-1].patches if p.get_gid()}
    assert label.get_position() == before
    for layer in ("content", "ink"):
        assert {cid + "." + layer for cid in records} <= patches.keys()
    owners = {r.get("tick_owner", cid) for cid, r in records.items()}
    assert {cid + ".allocation" for cid in owners} <= patches.keys()
    assert {"XT01", "XM01", "XN01"} <= records.keys()
    assert records["XN01"]["tick_owner"] == records["XM01"]["tick_owner"] == "XT01"
    assert "XN01.allocation" not in patches
    assert patches["XT01.allocation"].get_bbox().bounds == pytest.approx(
        (40, 165, 205, 10)
    )
    assert patches["XN01.ink"].get_bbox().x0 < 40
    assert patches["XN01.ink"].get_bbox().x1 > 245
    assert patches["XL01.content"].get_bbox().bounds == pytest.approx(
        records["XL01"]["box"]
    )
    slot = patches["XL01.allocation"].get_bbox()
    content = patches["XL01.content"].get_bbox()
    assert slot.x0 <= content.x0 <= content.x1 <= slot.x1
    assert slot.y0 <= content.y0 <= content.y1 <= slot.y1
    assert patches["XL01.ink"].get_height() > 0
    assert patches["AX01.allocation"].get_bbox().bounds == pytest.approx(
        (40, 15, 205, 150)
    )


def test_design_guide_card_can_hide_a_single_layer(make_figure):
    fig = make_figure(frame={"ax": {"xlim": [0, 10], "labels": {"x": "Time"}}})
    fig.render()
    boxes = fig._geometry["publication"]["guides"]["boxes"]
    fig.frame["publication_guides"] = "grid"
    boxes["content"]["visible"] = False
    boxes["allocation"]["stroke"] = 0.71
    design(fig)
    patches = {p.get_gid(): p for p in fig.fig.axes[-1].patches if p.get_gid()}
    assert not any(key.endswith(".content") for key in patches)
    assert patches["XL01.allocation"].get_linewidth() == pytest.approx(0.71)
    assert "XL01.ink" in patches


def test_reference_layout_follows_group_card():
    from jarvisplot.Figure.publication.reference import component_layout

    def layout(library):
        recipe = {
            "Publication": {
                "layout": ["main", "legend_stack"],
                "components": {
                    "FG01": {},
                    "DT01": {},
                    **{cid: {} for cid in library["groups"]["legend_stack"]},
                    "AX01": {
                        "kind": "panel",
                        "axis": "ax",
                        "x": "C0.7",
                        "y": "R0.4",
                        "w": "4C7",
                        "h": "3R2",
                    },
                },
            }
        }
        plan = compile_card(recipe, library)["Geometry"]["publication"]
        return component_layout(plan)[0]

    library = card("components")
    original = layout(library)
    assert original["DT01"]["box"] == original["AX01"]["box"]
    group = library["groups"]["legend_stack"]
    group["LG01"]["child_offset_pt"] = [1, 2]
    moved = layout(library)
    assert moved["LT02"]["box"].x == original["LT02"]["box"].x - 1
    assert moved["LG01"]["box"] == original["LG01"]["box"]
    group["LT02"]["x"] = 4
    with pytest.raises(ValueError, match="LT02 exceeds LI02"):
        layout(library)


@pytest.mark.parametrize(
    "key",
    ["extends", "component_overrides", "inherit", "component_set", "horizontal_card"],
)
def test_publication_rejects_implicit_or_secondary_declarations(key):
    recipe = card("rect")
    recipe["Publication"][key] = "rect"
    with pytest.raises(ValueError, match=key):
        compile_card(recipe)


@pytest.mark.parametrize(
    "path",
    sorted(p for p in (ROOT / "publication").glob("*.json") if p.stem != "components"),
    ids=lambda p: p.stem,
)
def test_publication_cards_are_independent(path, monkeypatch):
    recipe = json.loads(path.read_text())
    pub = recipe["Publication"]
    assert set(pub) <= {"components", "layout"}
    assert all("inherit" not in node for node in pub["components"].values())
    library = card("components")
    before = json.dumps([library, recipe])
    original_read = Path.read_text

    def isolated_read(self, *args, **kwargs):
        assert self.parent != ROOT / "publication" or self.name == "components.json"
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", isolated_read)
    for source in (None, library):
        result = compile_card(recipe, source)
        plan = result["Geometry"]["publication"]
        declared = list(pub["components"])
        if plan.get("legend_components"):
            declared.remove("LG01")  # The legend materializes only for labeled data.
        assert list(plan["components"]) == declared
    assert json.dumps([library, recipe]) == before


def test_card_does_not_import_other_local_components():
    recipe = card("rectRatio")
    nodes = recipe["Publication"]["components"]
    del nodes["LG01"]
    nodes["YL01"]["settings"]["fontsize"] = 19
    nodes["YT01"]["labels"]["fontsize"] = 9
    plan = compile_card(recipe)["Geometry"]["publication"]
    assert not plan["legend_components"]
    assert plan["components"]["RL01"]["spec"]["settings"]["fontsize"] == 12
    assert plan["components"]["RT01"]["spec"]["labels"]["fontsize"] == 6
    nodes["RL01"]["inherit"] = "YL01"
    with pytest.raises(ValueError, match="inherit"):
        compile_card(recipe)


def test_rect_inherits_geometry_and_nested_settings():
    library = card("components")
    recipe = card("rect")
    recipe["Publication"]["components"]["AX01"] = {"w": "4C6"}
    recipe["Publication"]["components"]["XL01"] = {"settings": {"fontsize": 9}}
    library["components"]["XL01"]["y"] = "R5.2"
    plan = compile_card(recipe, library)["Geometry"]["publication"]
    xl = plan["components"]["XL01"]
    assert xl["box"].y == 175
    assert xl["spec"]["settings"] == {"ha": "center", "va": "center", "fontsize": 9}
    assert "fontsize" not in library["components"]["XL01"]["settings"]
    assert plan["components"]["AX01"]["box"] == plan["components"]["DT01"]["box"]
    recipe["Publication"]["components"]["LG01"] = {"x": 30}
    plan = compile_card(recipe, library)["Geometry"]["publication"]
    with pytest.raises(ValueError, match="LG01 exceeds AX01"):
        plan["legend_components"]["ax"].resolve(plan, 1)


def test_rect_moves_native_labels_and_all_guides(make_figure):
    from jarvisplot.Figure.publication.guides import report_guides

    recipe = card("rect")
    nodes = recipe["Publication"]["components"]
    nodes["XL01"] = {
        "x": "C1.0",
        "y": "R5.2",
        "w": "4C4",
        "h": "0R4",
        "settings": {"fontsize": 9},
    }
    nodes["YL01"]["x"] = "C0.1"
    nodes["FT01"]["x"] = "C0.1"
    nodes["BR01"]["x"] = "C4.2"
    fig = make_figure(
        frame={
            "ax": {
                "xlim": [0, 10],
                "title": "Test",
                "labels": {"x": "Time", "y": "Flux"},
            }
        },
        recipe=recipe,
    )
    fig.render()
    ax = fig.axes["ax"].ax
    plan = fig._geometry["publication"]
    layout = plan["components"]
    assert ax.xaxis.label.get_fontsize() == 9
    for axis, cid in [(ax.xaxis, "XL01"), (ax.yaxis, "YL01")]:
        b = layout[cid]["box"]
        assert axis.label.get_position() == pytest.approx(
            ((b.x + b.w / 2) / 255, 1 - (b.y + b.h / 2) / 195)
        )
    assert fig._axis_headings["ax"]["title"].get_position()[0] == pytest.approx(5 / 255)
    assert fig.axes["axlogo"].get_position().x0 == pytest.approx(182 / 255)
    for text in fig.axes["axlogo"].texts:
        assert text.get_ha() == "right"
        assert text.get_position()[0] * 255 == pytest.approx(247)
        assert text.get_window_extent().x1 * 72 / fig.fig.dpi == pytest.approx(247)
    before = ax.xaxis.label.get_position()
    with report_guides(fig, "layout") as components:
        assert components is layout
        assert components["XL01"]["position"] == "C1.0  R5.2"
        assert components["XL01"]["size"] == "4C4 × 0R4"
    with report_guides(fig, "grid") as records:
        assert records["XL01"]["allocation"] == ["C1.0", "R5.2", "4C4", "0R4"]
        patch = next(
            p for p in fig.fig.axes[-1].patches if p.get_gid() == "XL01.allocation"
        )
        assert patch.get_bbox().bounds == pytest.approx((43, 175, 192, 20))
    assert ax.xaxis.label.get_position() == before


def test_rect_native_legend_uses_parent_and_child_offsets(make_figure):
    recipe = card("rect")
    nodes = recipe["Publication"]["components"]
    nodes["LG01"].update(x=2, y=1, symbol_width="0C5", text_settings={"fontsize": 6})
    fig = make_figure(recipe=recipe)
    ax = fig.axes["ax"].ax
    ax.plot([0, 1], [1, 0], label="A")
    ax.scatter([0.5], [0.5], label="B")
    legend = ax.legend(ncols=2, markerfirst=False)
    layout = fig._geometry["publication"]["components"]
    fig.render()
    assert ax.get_legend() is legend
    assert "GH01" not in layout
    outer, group = (layout[cid]["box"] for cid in ("LG01", "GP01"))
    assert (
        group.x - outer.x,
        group.y - outer.y,
        outer.right - group.right,
        outer.bottom - group.bottom,
    ) == (3, 3, 3, 3)
    assert layout["LS01"]["box"].w == 25
    assert layout["LT01"]["box"].w == 35
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        fig.fig.canvas.draw()
        renderer = fig.fig.canvas.get_renderer()
        assert np.array(
            legend.get_window_extent(renderer).bounds
        ) * 72 / dpi == pytest.approx((169, 149, 66, 26))
        for index, text in enumerate(legend.get_texts(), 1):
            slot = layout[f"LT{index:02d}"]["box"]
            bounds = text.get_window_extent(renderer)
            assert text.get_fontsize() == 6
            assert bounds.x0 * 72 / dpi == pytest.approx(slot.x)
            assert 195 - (bounds.y0 + bounds.y1) * 36 / dpi == pytest.approx(
                slot.y + slot.h / 2
            )


def test_rect_legend_groups_follow_cids_across_columns_and_dpi(make_figure):
    from jarvisplot.Figure.publication.guides import report_guides

    recipe = card("rect")
    spec = recipe["Publication"]["components"]["LG01"]
    spec["groups"] = [
        {"title": "Signal", "items": ["LI03", "LI01"]},
        {"title": "Background"},
    ]
    fig = make_figure(recipe=recipe)
    ax = fig.axes["ax"].ax
    for label in ("A", "B", "C"):
        ax.plot([], [], label=label)
    legend = ax.legend(ncols=2)
    fig.render()
    layout = fig._geometry["publication"]["components"]
    first, second = (layout[cid]["box"] for cid in ("GP01", "GP02"))
    assert (first.x, first.y, first.w, first.h) == (119, 18, 60, 30)
    assert second.x - first.right == 3
    assert (second.y, second.w, second.h) == (first.y, 60, 20)
    assert layout["LG01"]["box"].w == 129
    assert layout["LG01"]["box"].h == 36
    assert layout["GH01"]["box"].w == 60
    assert layout["LI03"]["box"].y == first.y + 10
    assert layout["LI01"]["box"].y == first.y + 20
    assert layout["LI02"]["box"].x == second.x
    assert layout["LI02"]["box"].y == second.y + 10
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        fig.fig.canvas.draw()
        renderer = fig.fig.canvas.get_renderer()
        children = dict(legend._legend_box.artist_groups())
        assert children["GH01"][0].get_text() == "Signal"
        assert children["GH02"][0].get_text() == "Background"
        assert children["GH02"][0].get_fontweight() == "bold"
        assert children["LT03"][0] is legend.get_texts()[2]
        for cid, artists in children.items():
            if not cid.startswith(("LT", "LS", "GH")):
                continue
            slot = layout[cid]["box"]
            bounds = artists[0].get_window_extent(renderer)
            if cid.startswith("LS"):
                assert (bounds.x0 + bounds.x1) * 36 / dpi == pytest.approx(
                    slot.x + slot.w / 2
                )
            else:
                assert bounds.x0 * 72 / dpi == pytest.approx(slot.x)
            assert 195 - (bounds.y0 + bounds.y1) * 36 / dpi == pytest.approx(
                slot.y + slot.h / 2
            )
    with report_guides(fig, "layout") as records:
        assert records is layout
        assert records["LT03"]["size"] == "1C0 × 0R2"
        gutters = [
            p.get_bbox().bounds
            for a in fig.fig.axes
            for p in a.patches
            if p.get_gid() == "LG01.gutter"
        ]
        assert gutters == [
            (116, 15, 129, 3),
            (116, 48, 129, 3),
            (116, 18, 3, 30),
            (179, 18, 3, 30),
            (242, 18, 3, 30),
        ]
    with report_guides(fig, "grid") as records:
        assert children.keys() <= records.keys()


def test_rect_legend_without_fixed_entry_count(make_figure):
    fig = make_figure()
    ax = fig.axes["ax"].ax
    for label in ("One", "Two", "Three", "Four"):
        ax.plot([], [], label=label)
    ax.legend(title="Data")
    fig.render()
    layout = fig._geometry["publication"]["components"]
    assert layout["GH01"]["spec"]["text"] == "Data"
    assert layout["LG01"]["box"].h == 56
    assert layout["LI04"]["box"].bottom == layout["LG01"]["box"].bottom - 3
    assert "GP02" not in layout


def test_rect_cropped_legend_tracks_figure_origin(make_figure, tmp_path):
    from matplotlib.transforms import Bbox

    fig = make_figure()
    ax = fig.axes["ax"].ax
    ax.plot([], [], label="Signal")
    ax.legend()
    fig.render()
    box = fig._geometry["publication"]["components"]["LG01"]["box"]
    crop = Bbox.from_bounds(box.x / 72, (195 - box.bottom) / 72, box.w / 72, box.h / 72)
    path = tmp_path / "legend.pdf"
    fig.fig.savefig(path, bbox_inches=crop)
    with fitz.open(path) as pdf:
        assert pdf[0].rect.width == pytest.approx(66)
        assert pdf[0].rect.height == pytest.approx(16)
        assert "Signal" in pdf[0].get_text()


@pytest.mark.parametrize("gutter", [0, 3, 5])
def test_rect_three_groups_share_one_gutter(gutter):
    recipe = card("rect")
    recipe["Publication"]["components"]["LG01"].update(
        groups=[{"items": ["LI01"]}, {"items": ["LI02"]}, {}], gutter_pt=gutter
    )
    plan = compile_card(recipe)["Geometry"]["publication"]
    layout = plan["legend_components"]["ax"].resolve(plan, 4)
    frame = layout["LG01"]["box"]
    assert frame.w == 180 + 4 * gutter
    assert frame.h == 20 + 2 * gutter
    for i in range(3):
        group = layout[f"GP{i + 1:02d}"]["box"]
        assert group.x == frame.x + gutter + i * (60 + gutter)
        assert group.y == frame.y + gutter
    assert group.right == frame.right - gutter


def test_rect_no_legend_has_no_placeholder_slots(make_figure):
    fig = make_figure(frame={"ax": {"xlim": [0, 10]}})
    fig.render()
    assert not any(
        cid.startswith(("LG", "GP", "GH", "LI", "LS", "LT")) for cid in design(fig)
    )


def test_rect_legend_width_and_anchor_can_change_independently():
    recipe = card("rect")
    spec = recipe["Publication"]["components"]["LG01"]
    spec.update(anchor="lower left", groups=[{"w": "2C0", "items": ["LI01"]}, {}])
    plan = compile_card(recipe)["Geometry"]["publication"]
    layout = plan["legend_components"]["ax"].resolve(plan, 3)
    group = layout["LG01"]["box"]
    assert (group.x, group.bottom, group.w, group.h) == (40, 165, 149, 26)
    assert layout["LT01"]["box"].w == 60
    assert layout["LT02"]["box"].w == 40
    assert layout["LS01"]["box"].w == layout["LS02"]["box"].w == 20


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        ({"groups": []}, "at least one"),
        ({"groups": [{}, {}]}, "only the last"),
        ({"groups": [{"items": ["LI01", "LI01"]}]}, "duplicate item"),
        ({"groups": [{"items": ["LI03"]}]}, "unknown legend item"),
        ({"groups": [{"items": ["LI01"]}]}, "unassigned"),
        ({"groups": [{"items": ["LI01", "LI02"]}, {}]}, "no legend items"),
        ({"group_width": "0C4"}, "wider"),
        ({"symbol_width": "0C4G"}, "invalid continuous"),
        ({"item_height": "0R0"}, "invalid continuous"),
        ({"gutter_pt": -1}, "gutter_pt"),
        ({"group_width": "6C0"}, "exceeds AX01"),
    ],
)
def test_invalid_legend_cards(patch, reason):
    recipe = card("rect")
    recipe["Publication"]["components"]["LG01"].update(patch)
    with pytest.raises(ValueError, match=reason):
        plan = compile_card(recipe)["Geometry"]["publication"]
        plan["legend_components"]["ax"].resolve(plan, 2)


def test_rect_title_slots_and_tick_ink_padding(make_figure):
    fig = make_figure(
        frame={
            "ax": {
                "title": "Oscillation",
                "labels": {"x": "Time", "y": "Flux"},
                "xlim": [0, 10],
                "ylim": [0, 2.7],
            }
        }
    )
    fig.render()
    layout = fig._geometry["publication"]["components"]
    title = layout["FT01"]["box"]
    panel = layout["AX01"]["box"]
    x_title = layout["XL01"]["box"]
    y_title = layout["YL01"]["box"]
    assert (title.x, title.y, title.right, title.h) == (48, 0, 240, 15)
    ax = fig.axes["ax"].ax
    assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == 12
    assert (x_title.y, x_title.h, x_title.bottom) == (175, 20, 195)
    assert x_title.y == layout["XT01"]["box"].bottom
    assert (y_title.x, y_title.w, y_title.right) == (0, 20, 20)
    assert y_title.right == layout["YT01"]["box"].x
    assert layout["YT01"]["box"].w == 20
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        fig.fig.canvas.draw()
        renderer = fig.fig.canvas.get_renderer()
        for side in ("bottom", "left"):
            labels = fig._publication_edges["ax", side][1]
            assert labels
            for text in labels:
                assert text.get_fontsize() == 6
                ink = text.get_window_extent(renderer)
                pad = (
                    195 - ink.y1 * 72 / dpi - panel.bottom
                    if side == "bottom"
                    else panel.x - ink.x1 * 72 / dpi
                )
                assert pad == pytest.approx(2)


def test_rect_brand_ink_and_logo_share_edges_in_pdf(make_figure, tmp_path):
    fig = make_figure(frame={"ax": {"xlim": [0, 10]}})
    fig.render()
    slots = fig._geometry["publication"]["components"]
    icon = slots["IC01"]["box"]
    credit = slots["CR01"]["box"]
    assert (icon.x, icon.bottom, icon.w, icon.h) == (5, 190, 15, 15)
    assert (credit.y, credit.bottom) == (icon.y, icon.bottom)
    assert [t.get_fontsize() for t in fig.axes["axlogo"].texts] == [7, 8]
    path = tmp_path / "brand.pdf"
    fig.fig.savefig(path)
    with fitz.open(path) as pdf:
        page = pdf[0]
        logo = fitz.Rect(page.get_image_info()[0]["bbox"])
        assert (logo.x0, page.rect.y1 - logo.y1) == pytest.approx((5, 5), abs=0.01)
        # Rasterize only the credit at 20 pixels per point. Font metric boxes
        # include empty space above and below these particular glyphs.
        region = fitz.Rect(credit.x, credit.y - 1, credit.right + 2, credit.bottom + 1)
        pixels = page.get_pixmap(
            matrix=fitz.Matrix(20, 20), clip=region, colorspace=fitz.csGRAY
        )
        image = np.frombuffer(pixels.samples, np.uint8).reshape(
            pixels.height, pixels.width
        )
        for line in np.array_split(image, 2, axis=0):
            cols = np.flatnonzero((line < 160).any(axis=0))
            assert region.x0 + (cols[-1] + 1) / 20 == pytest.approx(
                credit.right, abs=0.1
            )
        rows = np.flatnonzero((image < 160).any(axis=1))
        assert region.y0 + rows[0] / 20 == pytest.approx(logo.y0, abs=0.1)
        assert region.y0 + (rows[-1] + 1) / 20 == pytest.approx(logo.y1, abs=0.1)


def test_rect_credit_settings_follow_the_card(make_figure):
    recipe = card("rect")
    lines = recipe["Publication"]["components"]["CR01"]["settings"]["lines"]
    lines[0]["fontsize"] = 6
    lines[1]["fontsize"] = 7
    fig = make_figure(recipe=recipe, frame={"ax": {"xlim": [0, 10]}})
    fig.render()
    for text, size, edge in zip(fig.axes["axlogo"].texts, (6, 7), ("top", "bottom")):
        assert text.get_fontsize() == size
        assert text.get_va() == edge
        ink = text.get_window_extent()
        assert (
            ink.y1 if edge == "top" else ink.y0
        ) * 72 / fig.fig.dpi == pytest.approx(20 if edge == "top" else 5)


def test_rect_rejects_intersecting_endpoint_labels(make_figure):
    recipe = card("rect")
    for cid in ("XT01", "YT01"):
        recipe["Publication"]["components"][cid]["labels"].update(
            fontsize=6, pad=2, format=".1f"
        )
    fig = make_figure(recipe=recipe, frame={"ax": {"xlim": [0, 1], "ylim": [0, 1]}})
    with pytest.raises(ValueError, match="ink collision: .*bottom.*left"):
        fig.render()


def test_rect_brand_rejects_an_overlapping_endpoint_label(make_figure):
    recipe = card("rect")
    recipe["Publication"]["components"]["XT01"]["component"] = "XTicksOut"
    fig = make_figure(recipe=recipe, frame={"ax": {"xlim": [0, 10]}})
    with pytest.raises(ValueError, match="ink collision: .*bottom.*Powered by"):
        fig.render()


def reserve_three_row_ticks(recipe):
    """Leave the bottom-left credit clear of a 15 pt bottom tick strip."""
    publication = recipe["Publication"]
    publication["components"]["AX01"]["h"] = "4R2"
    for cid in ("DT01", "YL01"):
        publication["components"][cid]["h"] = "4R2"


def test_rect_moves_data_and_tick_bands(make_figure):
    recipe = card("rect")
    nodes = recipe["Publication"]["components"]
    reserve_three_row_ticks(recipe)
    nodes["DT01"].update(x=1, y=1, w="4C5", h="4R1")
    nodes["XT01"]["component"] = "XTicksOut"
    fig = make_figure(frame={"ax": {"xlim": [0, 1], "ylim": [0, 1]}}, recipe=recipe)
    ax = fig.axes["ax"].ax
    (line,) = ax.plot([0, 1], [0, 1])
    points = ax.scatter([0.25], [0.75])
    fig.render()
    layout = fig._geometry["publication"]["components"]
    data = layout["DT01"]["box"]
    assert data.x == 43 and data.y == 20
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        fig.fig.canvas.draw()
        coords = line.get_transform().transform(line.get_xydata()) * 72 / dpi
        assert coords[0] == pytest.approx((data.x, 195 - data.bottom))
        assert coords[1] == pytest.approx((data.right, 195 - data.y))
        assert points.get_offset_transform().transform(
            [0.25, 0.75]
        ) * 72 / dpi == pytest.approx((data.x + data.w / 4, 195 - data.y - data.h / 4))
        mark = next(t for t in ax.lines if t.get_gid() == "AX01.bottom.major")
        location = mark.get_transform().transform(mark.get_xydata()) * 72 / dpi
        assert location[0, 0] == pytest.approx(layout["XT01"]["box"].x)
        label = fig._publication_edges["ax", "bottom"][1][0]
        bounds = label.get_window_extent(fig.fig.canvas.get_renderer())
        assert (bounds.x0 + bounds.x1) * 36 / dpi == pytest.approx(
            layout["AX01"]["box"].x
        )


def test_rect_trailing_gutter_is_explicit():
    recipe = card("rect")
    ax = recipe["Publication"]["components"]["AX01"]
    assert ax["h"] == "4R3G"
    layout = compile_card(recipe)["Geometry"]["publication"]["components"]
    assert layout["AX01"]["box"].bottom == 165
    assert layout["AX01"]["size"] == "4C6 × 4R3G"
    ax["h"] = "4R3+G"
    with pytest.raises(ValueError, match="invalid R span"):
        compile_card(recipe)
    ax["h"] = "4R3G"
    ax["w"] = "4C6G"
    with pytest.raises(ValueError, match="not a valid span"):
        compile_card(recipe)


@pytest.mark.parametrize(
    "axis, cid, side", [("X", "XT01", "bottom"), ("Y", "YT01", "left")]
)
@pytest.mark.parametrize(
    "component, direction, labels",
    [
        ("TicksIn", "in", True),
        ("TicksOut", "out", True),
        ("TicksInOut", "inout", True),
        ("TicksInOnly", "in", False),
        ("TicksOutOnly", "out", False),
        ("TicksInOutOnly", "inout", False),
        ("LabelsOnly", None, True),
        ("None", None, False),
    ],
)
def test_standard_ticks_reserve_only_external_space(
    make_figure, axis, cid, side, component, direction, labels
):
    recipe = card("rect")
    if axis == "X" and labels and direction in ("out", "inout"):
        reserve_three_row_ticks(recipe)
    recipe["Publication"]["components"][cid] = {"component": axis + component}
    fig = make_figure(frame={"ax": {"xlim": [0, 10], "ylim": [0, 10]}}, recipe=recipe)
    fig.render()
    ax = fig.axes["ax"].ax
    layout = fig._geometry["publication"]["components"]
    panel = layout["AX01"]["box"]
    box = layout[cid]["box"]
    outside = 5 if direction in ("out", "inout") else 0
    depth = outside + (10 if axis == "X" else 20) * labels
    if axis == "X":
        assert (box.x, box.y, box.w, box.h) == (panel.x, panel.bottom, panel.w, depth)
    else:
        assert (box.right, box.y, box.w, box.h) == (panel.x, panel.y, depth, panel.h)
    _, numbers, _ = fig._publication_edges["ax", side]
    assert bool(numbers) == labels
    lines = [line for line in ax.lines if line.get_gid() == f"AX01.{side}.major"]
    assert bool(lines) == bool(direction)
    for dpi in (72, 216):
        fig.fig.set_dpi(dpi)
        fig.fig.canvas.draw()
        if lines:
            line = lines[0]
            xy = line.get_transform().transform(line.get_xydata()) * 72 / dpi
            delta = (
                xy[:, 1] - (195 - panel.bottom) if axis == "X" else xy[:, 0] - panel.x
            )
            assert delta == pytest.approx(
                {"in": [3.5, 0], "out": [0, -3.5], "inout": [1.75, -1.75]}[direction]
            )
        if labels:
            r = numbers[0].get_window_extent(fig.fig.canvas.get_renderer())
            if axis == "X":
                assert (r.x0 + r.x1) * 36 / dpi == pytest.approx(panel.x)
                assert 195 - (r.y0 + r.y1) * 36 / dpi == pytest.approx(
                    panel.bottom + outside + 5
                )
            else:
                assert r.x1 * 72 / dpi == pytest.approx(panel.x - outside - 5.5)


def test_tick_settings_reflow_after_yaml_and_preserve_opposite_sides(make_figure):
    recipe = card("rect")
    nodes = recipe["Publication"]["components"]
    reserve_three_row_ticks(recipe)
    nodes["XT01"].update(h=3, labels={"fontsize": 8})
    nodes["YT02"]["component"] = "YTicksOutOnly"
    fig = make_figure(
        recipe=recipe,
        frame={
            "ax": {
                "xlim": [0, 10],
                "ylim": [0, 10],
                "sides": {"top": {"minor": {"direction": "out"}}},
            }
        },
    )
    fig.render()
    plan = fig._geometry["publication"]
    layout = plan["components"]
    assert layout["XT01"]["box"].h == 15
    assert layout["XT02"]["box"].h == 5
    assert layout["XT02"]["box"].bottom == layout["AX01"]["box"].y
    assert layout["YT01"]["box"].w == 20
    assert layout["YT02"]["box"].w == 5
    assert layout["YT02"]["box"].x == layout["AX01"]["box"].right
    assert all(t.get_fontsize() == 8 for t in fig._publication_edges["ax", "bottom"][1])
    assert design(fig) is layout
    assert not any(
        p.get_height() < 0 or p.get_width() < 0 for p in fig.fig.axes[-1].patches
    )


@pytest.mark.parametrize(
    "change",
    [
        {"component": "bad"},
        {"component": "YTicksOut"},
        {"side": "top"},
        {"h": -1},
        {"component": "XTicksOut", "h": 1},
        {"w": "4C6"},
    ],
)
def test_bad_tick_bindings(change):
    recipe = card("rect")
    recipe["Publication"]["components"]["XT01"].update(change)
    with pytest.raises(ValueError, match="XT0"):
        compile_card(recipe)
