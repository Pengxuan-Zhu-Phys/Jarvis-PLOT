from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from jarvisplot.Figure.figure import Figure
from jarvisplot.core_assets import load_styles


def _logger():
    return SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )


@pytest.mark.parametrize(
    ("position", "expected_position", "expected_ha"),
    [
        ("top", (0.005, 1.0), "left"),
        ("center", (0.5, 1.0), "center"),
        ("right", (0.995, 1.0), "right"),
    ],
)
def test_ax_title_position_maps_to_internal_axes_text_params(
    position, expected_position, expected_ha
):
    raw_fig = plt.figure()
    fig = Figure()
    fig.logger = _logger()
    fig.fig = raw_fig
    fig.frame = {
        "ax": {
            "title": "A title",
            "title_params": {
                "position": position,
                "fontsize": 15,
            },
            "labels": {},
            "ticks": {},
        }
    }

    fig.ax = {"rect": [0.1, 0.1, 0.8, 0.8]}

    raw_ax = fig.axes["ax"].ax
    assert len(raw_ax.texts) == 1
    title = raw_ax.texts[0]
    assert title.get_text() == "A title"
    assert title.get_position() == expected_position
    assert title.get_ha() == expected_ha
    assert title.get_va() == "bottom"
    assert title.get_fontsize() == 15
    assert title.get_transform() == raw_ax.transAxes
    plt.close(raw_fig)


def test_a4paper_2x1_rect_cards_define_default_title_params():
    cards_dir = Path(__file__).resolve().parents[1] / "jarvisplot" / "cards" / "a4paper" / "2x1"
    for filename in ("rect.json", "rect_cmap.json", "rect5x1.json"):
        card = json.loads((cards_dir / filename).read_text(encoding="utf-8"))
        axis_name = "ax0" if filename == "rect5x1.json" else "ax"
        title_params = card["Frame"][axis_name]["title_params"]
        assert title_params["position"] == "top"
        assert not {"x", "y", "ha", "va"}.intersection(title_params)


def test_a4paper_2x1_rect_default_axis_labels_are_centered():
    cards_dir = Path(__file__).resolve().parents[1] / "jarvisplot" / "cards" / "a4paper" / "2x1"
    card = json.loads((cards_dir / "rect.json").read_text(encoding="utf-8"))
    labels = card["Frame"]["ax"]["labels"]

    assert labels["xlabel"]["loc"] == "center"
    assert labels["ylabel"]["loc"] == "center"
    assert labels["ylabel_coords"]["y"] == 0.5


def test_a4paper_2x1_rect_debug_parameters_are_loaded_from_style_card():
    cards_dir = Path(__file__).resolve().parents[1] / "jarvisplot" / "cards" / "a4paper" / "2x1"
    card = json.loads((cards_dir / "rect.json").read_text(encoding="utf-8"))
    debug = card["Debug"]

    fig = Figure()
    fig.logger = _logger()
    fig.jpstyles = load_styles(fig.load_path)
    fig.style = ["a4paper_2x1", "rect"]

    assert fig._debug_config["numbered_axes"]["marker_step"] == debug["numbered_axes"]["marker_step"]
    assert fig._debug_config["panel"]["entry_gap"] == debug["panel"]["entry_gap"]


def test_a4paper_2x1_rectratio_card_loads_axr_as_rect_axes():
    cards_dir = Path(__file__).resolve().parents[1] / "jarvisplot" / "cards" / "a4paper" / "2x1"
    card = json.loads((cards_dir / "rectratio.json").read_text(encoding="utf-8"))

    assert "axr" in card["Frame"]["axes"]
    assert card["Frame"]["ax"]["ticks"]["both"]["labeltop"] is False
    assert card["Frame"]["ax"]["ticks"]["both"]["labelbottom"] is False
    assert card["Frame"]["axr"]["ticks"]["both"]["bottom"] is True
    assert card["Frame"]["axr"]["labels"]["xlabel"]["loc"] == "center"

    fig = Figure()
    fig.logger = _logger()
    fig.jpstyles = load_styles(fig.load_path)
    fig.style = ["a4paper_2x1", "rectRatio"]
    fig.fig = plt.figure(**fig.frame["figure"])
    fig.load_axes()

    assert "axr" in fig.axes
    assert fig.axes["axr"]._type == "rect"
    assert fig.axes["axr"].get_position().bounds == pytest.approx(
        card["Frame"]["axes"]["axr"]["rect"]
    )
    plt.close(fig.fig)


def test_axlogo_scales_to_replacement_icon_dimensions():
    raw_fig = plt.figure(figsize=(3.3, 2.75))
    fig = Figure()
    fig.logger = _logger()
    fig.fig = raw_fig
    fig.frame = {
        "axlogo": {"file": "&JP/jarvisplot/cards/icons/JarvisHEP.png"},
    }

    # Deliberately retain the legacy card limits.  The logo loader must use
    # the actual replacement image dimensions instead of 0..1024.
    fig.axlogo = {
        "rect": [0.01, 0.01, 0.06, 0.072],
        "frameon": False,
        "xlim": [0, 1024],
        "ylim": [1024, 0],
    }

    raw_ax = fig.axes["axlogo"]
    image = raw_ax.images[0]
    image_height, image_width = image.get_array().shape[:2]
    assert raw_ax.get_xlim() == pytest.approx((0.0, image_width))
    assert raw_ax.get_ylim() == pytest.approx((image_height, 0.0))
    assert image.get_interpolation() == "none"
    assert image.get_extent() == pytest.approx(
        (0.0, image_width, image_height, 0.0)
    )
    plt.close(raw_fig)


@pytest.mark.parametrize("axis_name", ["ax1", "ax2", "ax3", "ax4"])
def test_numbered_axis_titles_only_render_on_ax0(axis_name):
    warnings = []
    raw_fig = plt.figure()
    fig = Figure()
    fig.logger = SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        warning=lambda message: warnings.append(message),
    )
    fig.fig = raw_fig
    fig.frame = {
        "ax0": {
            "title": "Top panel",
            "title_params": {"position": "center"},
            "labels": {},
            "ticks": {},
        },
        axis_name: {
            "title": f"Ignored {axis_name}",
            "labels": {},
            "ticks": {},
        },
    }

    fig._ensure_numbered_rect_axes("ax0", {"rect": [0.1, 0.55, 0.8, 0.35]})
    fig._ensure_numbered_rect_axes(axis_name, {"rect": [0.1, 0.1, 0.8, 0.35]})

    assert len(fig.axes["ax0"].ax.texts) == 1
    assert len(fig.axes[axis_name].ax.texts) == 0
    assert warnings == [
        f"Ignoring title for axes '{axis_name}': title rendering is only supported on 'ax0'."
    ]
    plt.close(raw_fig)


def test_title_text_coordinates_override_position_preset():
    warnings = []
    raw_fig = plt.figure()
    fig = Figure()
    fig.logger = SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        warning=lambda message: warnings.append(message),
    )
    fig.fig = raw_fig
    fig.frame = {
        "ax": {
            "title": "A title",
            "title_params": {"position": "right", "x": 0.0, "y": 0.0, "ha": "left"},
            "labels": {},
            "ticks": {},
        }
    }

    fig.ax = {"rect": [0.1, 0.1, 0.8, 0.8]}

    title = fig.axes["ax"].ax.texts[0]
    assert title.get_position() == (0.0, 0.0)
    assert title.get_ha() == "left"
    assert not warnings
    plt.close(raw_fig)


@pytest.mark.parametrize("title, subtitle, stacked", [
    ("Scan results", "12 points", False),
    ("Parameter scan results", "SPheno + micrOMEGAs", True),
    (None, "Standalone subtitle", False),
])
def test_paper_axis_headings_fit_the_export(title, subtitle, stacked):
    from jarvisplot.Figure.axis_titles import fit_axis_headings

    fig = Figure()
    fig.logger = _logger()
    fig.jpstyles = load_styles(fig.load_path)
    fig.style = ["a4paper_2x1", "rectcmap"]
    fig.frame = {"ax": {"title": title, "subtitle": subtitle,
                        "subtitle_params": {"color": "navy", "style": "italic"}}}
    fig.fig = plt.figure(**fig.frame["figure"])
    fig.load_axes()
    fit_axis_headings(fig)
    fig.fig.canvas.draw()
    renderer = fig.fig.canvas.get_renderer()
    text = fig.ax.texts[-1]
    assert text.get_ha() == "right"
    assert text.get_color() == "navy"
    assert text.get_fontstyle() == "italic"
    box = text.get_window_extent(renderer)
    assert fig.ax.bbox.ymax <= box.ymin < box.ymax <= fig.fig.bbox.ymax
    if title:
        heading = fig.ax.texts[0]
        assert heading.get_fontsize() > text.get_fontsize()
        main = heading.get_window_extent(renderer)
        assert main.ymax <= fig.fig.bbox.ymax
        if stacked:
            assert box.ymax < main.ymin
        else:
            assert main.xmax < box.xmin
            assert heading.get_transform().transform(heading.get_position())[1] == pytest.approx(
                text.get_transform().transform(text.get_position())[1])


def test_headings_clear_a_colorbar_above_the_axes():
    from jarvisplot.Figure.axis_titles import fit_axis_headings

    fig = Figure()
    fig.logger = _logger()
    fig.jpstyles = load_styles(fig.load_path)
    fig.style = ["a4paper_4x1", "rectcmap"]
    fig.frame = {"ax": {"title": "Scan", "subtitle": "12 points"}}
    fig.fig = plt.figure(**fig.frame["figure"])
    fig.load_axes()
    fit_axis_headings(fig)
    fig.fig.canvas.draw()
    renderer = fig.fig.canvas.get_renderer()
    colorbar = fig.axc.get_tightbbox(renderer)
    for text in fig.ax.texts:
        box = text.get_window_extent(renderer)
        assert fig.ax.bbox.ymax < box.ymin < box.ymax < colorbar.ymin


def test_subtitle_honors_native_text_parameters_and_coordinates():
    fig = Figure()
    fig.logger = _logger()
    fig.fig = plt.figure()
    fig.frame = {"ax": {"subtitle": "Manual", "subtitle_params": {
        "position": [0.25, 0.6], "horizontalalignment": "center",
        "verticalalignment": "top", "size": 7, "rotation": 30, "transform": "figure",
        "bbox": {"facecolor": "white"}}, "labels": {}, "ticks": {}}}
    fig.ax = {"rect": [0.1, 0.1, 0.8, 0.8]}
    label, = fig.ax.texts
    assert label.get_transform() is fig.fig.transFigure
    assert label.get_position() == (0.25, 0.6)
    assert (label.get_ha(), label.get_va(), label.get_fontsize(), label.get_rotation()) == (
        "center", "top", 7, 30)
    assert label.get_bbox_patch() is not None


def test_side_axes_honour_manual_tick_positions():
    """`ticks.<axis>.positions` used to be read on ax and the colorbars only.

    has_manual_ticks already looked at this node for axr/axl/axb, but nothing
    applied it, so a side panel silently kept matplotlib's auto locator.
    """
    from types import SimpleNamespace

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jarvisplot.Figure.layout_runtime import ensure_rect_axes

    raw_fig = plt.figure(figsize=(3.3, 3.0))
    fig = SimpleNamespace(
        fig=raw_fig,
        axes={},
        logger=_logger(),
        frame={
            "axl": {
                "xlim": [0.0, 1.0],
                "ylim": [-1.0, 1.0],
                "ticks": {
                    "y": {
                        "positions": [-1.0, -0.5, 0.0, 0.5, 1.0],
                        "labels": ["a", "b", "c", "d", "e"],
                    }
                },
            }
        },
    )
    try:
        ax = ensure_rect_axes(fig, "axl", {"rect": [0.101, 0.226, 0.095, 0.722]})
        assert list(ax.ax.get_yticks()) == [-1.0, -0.5, 0.0, 0.5, 1.0]
        assert [t.get_text() for t in ax.ax.get_yticklabels()] == list("abcde")
    finally:
        plt.close(raw_fig)


def test_manual_ticks_do_not_expand_explicit_axis_limits():
    """Out-of-range manual ticks must not override an explicit frame limit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jarvisplot.Figure.layout_runtime import apply_manual_ticks

    raw_fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.set_ylim(200, 400)
    apply_manual_ticks(
        SimpleNamespace(logger=_logger()),
        ax,
        "y",
        {
            "positions": [200, 300, 400, 500, 600],
            "labels": ["200", "300", "400", "500", "600"],
        },
    )

    assert ax.get_ylim() == pytest.approx((200.0, 400.0))
    assert list(ax.get_yticks()) == [200, 300, 400, 500, 600]
    plt.close(raw_fig)
