"""Whole-figure regressions for defects met while writing the manual scenes.

Each test renders a small scene through ``JarvisPLOT`` the way ``jplot <yaml>``
does and looks at the figure that came out: the method that used to raise, the
badge controlled by ``--print``, the card list that used to be
appended to instead of replaced, and the two cards whose labels left the page
or sat on the tick labels.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from loguru import logger
from matplotlib.backends.backend_agg import FigureCanvasAgg

from jarvisplot.core import JarvisPLOT
from jarvisplot.Figure.figure import Figure


@pytest.fixture(autouse=True)
def _reset_logging_and_figures():
    plt.close("all")
    yield
    plt.close("all")
    logger.remove()


@pytest.fixture
def figures(monkeypatch):
    """The jarvisplot ``Figure`` objects that were saved, in order."""
    saved: list[Figure] = []
    original = Figure.savefig

    def spy(self, *args, **kwargs):
        saved.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy)
    return saved


def _write_data(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.1, 2.0, 120)
    y = rng.uniform(0.1, 2.0, 120)
    r2 = (x - 1.0) ** 2 + (y - 1.0) ** 2
    pd.DataFrame({"x": x, "y": y, "z": np.exp(-r2), "LogL": -0.5 * r2 / 0.04}).to_csv(
        tmp_path / "samples.csv", index=False
    )
    steps = np.arange(300)
    log_volume = -steps / 100.0
    log_like = -20.0 * np.exp(log_volume)
    log_weight = log_like + log_volume + np.log(1.0 - np.exp(-1.0 / 100.0))
    pd.DataFrame(
        {
            # HEP's nested CSV also carries parameter columns. A mixed scene
            # must not prune its diagnostics to the scatter's x/y demand.
            "x": np.linspace(0.0, 1.0, steps.size),
            "y": np.linspace(1.0, 0.0, steps.size),
            "log_PriorVolume": log_volume,
            "log_Like": log_like,
            "log_weight": log_weight,
            "log_Evidence": np.logaddexp.accumulate(log_weight),
            "log_Evidence_err": np.full(steps.size, 0.05),
            "samples_nlive": np.full(steps.size, 100),
            "samples_it": steps,
        }
    ).to_csv(tmp_path / "dynesty.csv", index=False)


def _render(tmp_path: Path, figs: list[dict], *options: str) -> int:
    _write_data(tmp_path)
    config = {
        "DataSet": [
            {"name": "samples", "type": "csv", "path": "samples.csv"},
            {"name": "dynesty", "type": "csv", "path": "dynesty.csv"},
        ],
        "Figures": figs,
        "output": {"dir": "./plots", "formats": ["png"], "dpi": 40},
    }
    path = tmp_path / "plot.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    try:
        JarvisPLOT(argv=[str(path), *options]).init()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _layer(method: str, coordinates: dict, *, axes: str = "ax", **extra) -> dict:
    return {
        "name": f"{method}_layer",
        "axes": axes,
        "method": method,
        "data": [{"source": "samples"}],
        "coordinates": {k: {"expr": v} for k, v in coordinates.items()},
        **extra,
    }


def _figure(name: str, layers: list[dict], *, style=("a4paper_2x1", "rect"), **extra) -> dict:
    return {"name": name, "style": list(style), "layers": layers, **extra}


def _png(tmp_path: Path, name: str) -> Path:
    return tmp_path / "plots" / f"{name}.png"


# --------------------------------------------------------------------------- #
# Methods that could not render
# --------------------------------------------------------------------------- #


def test_voronoif_layer_renders(tmp_path):
    figs = [
        _figure(
            "vf",
            [
                _layer(
                    "voronoif",
                    {"x": "x", "y": "y", "where": "LogL > -2"},
                    style={"hatch": "///", "facecolor": "none", "edgecolor": "#cc3311"},
                )
            ],
            frame={"ax": {"xlim": [0, 2], "ylim": [0, 2]}},
        ),
        _figure(
            "vf_all",
            [_layer("voronoif", {"x": "x", "y": "y"})],
            frame={"ax": {"xlim": [0, 2], "ylim": [0, 2]}},
        ),
    ]

    assert _render(tmp_path, figs) == 0
    assert _png(tmp_path, "vf").is_file()
    assert _png(tmp_path, "vf_all").is_file()


def test_triplot_layer_renders_on_rect_axes(tmp_path):
    figs = [
        _figure(
            "tp",
            [_layer("triplot", {"x": "x", "y": "y"}, style={"linewidth": 0.3})],
            frame={"ax": {"xlim": [0, 2], "ylim": [0, 2]}},
        )
    ]

    assert _render(tmp_path, figs) == 0
    assert _png(tmp_path, "tp").is_file()


def test_triplot_layer_renders_on_ternary_axes(tmp_path):
    figs = [
        _figure(
            "tp_tri",
            [_layer("triplot", {"left": "x", "right": "y", "bottom": "z"}, axes="axtri")],
            style=("a4paper_2x1", "Ternary"),
            frame={"axtri": {"labels": {"left": "A", "bottom": "B", "right": "C"}}},
        )
    ]

    assert _render(tmp_path, figs) == 0
    assert _png(tmp_path, "tp_tri").is_file()


# --------------------------------------------------------------------------- #
# frame.* merged over the card
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [False, True])
def test_frame_rejects_logo_switch(value):
    fig = Figure()
    with pytest.raises(ValueError, match='use --print'):
        fig.frame = {"axlogo": value}


def test_print_controls_the_badge(tmp_path, figures):
    fig = _figure("badge", [_layer("scatter", {"x": "x", "y": "y"})])
    assert _render(tmp_path, [fig]) == 0
    assert "axlogo" in figures[-1].axes
    assert _render(tmp_path, [fig], "--print") == 0
    assert "axlogo" not in figures[-1].axes


@pytest.mark.parametrize("family", ["a4paper_1x1", "gambit_1x1"])
def test_full_width_ternary_cards_render(tmp_path, figures, family):
    fig = _figure(
        family,
        [_layer("scatter", {"left": "x", "right": "y", "bottom": "z"}, axes="axtri")],
        style=(family, "Ternary"),
        frame={"axtri": {"labels": {"left": "A", "bottom": "B", "right": "C"}}},
    )
    assert _render(tmp_path, [fig]) == 0
    assert _png(tmp_path, family).is_file()
    assert {"axtri", "axlogo"} <= set(figures[-1].axes)
    assert figures[-1].fig.get_size_inches() == pytest.approx([6.7, 5.6])
    assert _render(tmp_path, [fig], "--print") == 0
    assert "axtri" in figures[-1].axes
    assert "axlogo" not in figures[-1].axes


def test_frame_list_replaces_the_cards_list(tmp_path, figures):
    rect = [0.2, 0.168, 0.74, 0.775]
    figs = [
        _figure(
            "rect",
            [_layer("scatter", {"x": "x", "y": "y"})],
            frame={"axes": {"ax": {"rect": rect}}},
        )
    ]

    assert _render(tmp_path, figs) == 0
    assert list(figures[0].axes["ax"].ax.get_position().bounds) == pytest.approx(rect)


def test_layer_without_method_is_announced_when_it_is_drawn():
    warnings: list[str] = []
    fig = Figure()
    fig.logger = SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        warning=lambda message, *args, **kwargs: warnings.append(str(message)),
    )
    fig.axes = {"ax": SimpleNamespace(layers=[])}

    fig.layers = [
        {"name": "implicit", "axes": "ax", "coordinates": {"x": {"expr": "x"}, "y": {"expr": "y"}}},
        {"name": "explicit", "axes": "ax", "method": "plot", "coordinates": {}},
    ]

    assert len(warnings) == 1
    assert "implicit" in warnings[0] and "scatter" in warnings[0]
    assert fig._render_queue[0][1]["method"] == "scatter"


# --------------------------------------------------------------------------- #
# Cards: labels inside the page, clear of the tick numbers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("axis_name", "card"), [("ax", "rectcmap"), ("ax0", "rect_5x1")])
def test_inward_ticks_remain_visible_over_dense_scatter(tmp_path, figures, axis_name, card):
    fig = _figure(
        "ticks",
        [_layer("scatter", {"x": "x", "y": "y"}, axes=axis_name,
                style={"marker": "s", "s": 10000, "color": "#ff99cc", "linewidths": 0})],
        style=("a4paper_2x1", card),
        frame={axis_name: {
            "xlim": [0, 2], "ylim": [0, 2],
            "ticks": {
                "both": {"zorder": 1000, "direction": "in", "top": True, "right": True},
                "major": {"length": 10, "width": 2.4},
                "minor": {"length": 5, "width": 1.6},
                "x": {"positions": [0.5, 1.0, 1.5]},
                "y": {"positions": [0.5, 1.0, 1.5]},
            },
        }},
    )
    assert _render(tmp_path, [fig]) == 0
    figure = figures[0]
    ax = figure.axes[axis_name].ax
    _drawn(figure)
    pixels = np.asarray(figure.fig.canvas.buffer_rgba())
    middle = ax.transData.transform((1.0, 1.0))
    inset = 5 * figure.fig.dpi / 72  # Halfway along a 10 pt inward major tick.
    points = [(middle[0], ax.bbox.y0 + inset), (middle[0], ax.bbox.y1 - inset),
              (ax.bbox.x0 + inset, middle[1]), (ax.bbox.x1 - inset, middle[1])]
    for x, y in points:
        col, row = int(round(x)), pixels.shape[0] - 1 - int(round(y))
        patch = pixels[row - 1:row + 2, col - 1:col + 2, :3]
        assert np.any(np.all(patch < 60, axis=-1)), "Scatter covered an inward tick"


@pytest.mark.parametrize(("axisbelow", "expected"), [(True, 0.5), (False, 2.5), ("line", 1.5)])
def test_explicit_grid_axisbelow_keeps_precedence_over_tick_zorder(tmp_path, figures, axisbelow, expected):
    fig = _figure(
        "grid-order", [_layer("scatter", {"x": "x", "y": "y"})],
        frame={"ax": {"ticks": {"both": {"zorder": 1000}},
                      "grid": {"major": {"visible": True}, "axisbelow": axisbelow}}},
    )
    assert _render(tmp_path, [fig]) == 0
    ax = figures[0].axes["ax"].ax
    assert ax.xaxis.get_zorder() == expected
    assert ax.yaxis.get_zorder() == expected


def _drawn(fig: Figure):
    """A renderer for ``fig`` after a fresh draw.

    The saved figure was drawn at the output dpi, and a text's stored position
    is in pixels of that draw; measuring it at another dpi without drawing
    again compares two different scales.
    """
    canvas = FigureCanvasAgg(fig.fig)
    canvas.draw()
    return canvas.get_renderer()


def _extent(artist, renderer):
    return artist.get_window_extent(renderer)


def test_gambit_rectcmap_colorbar_label_clears_the_ticks_and_the_page(tmp_path, figures):
    figs = [
        _figure(
            "gambit",
            [_layer("scatter", {"x": "x", "y": "y", "c": "LogL"}, colorbar="axc")],
            style=("gambit_2x1", "rectcmap"),
            frame={"axc": {"label": {"ylabel": "$\\log\\mathcal{L}$"}}},
        )
    ]

    assert _render(tmp_path, figs) == 0
    fig = figures[0]
    renderer = _drawn(fig)
    axc = fig.axes["axc"]
    label = _extent(axc.yaxis.label, renderer)
    ticks = [
        _extent(tick.label2, renderer)
        for tick in axc.yaxis.get_major_ticks()
        if tick.label2.get_visible() and tick.label2.get_text()
    ]

    assert ticks
    # FreeType glyph metrics are quantized to 1/64 of a display pixel.
    # Touching bounds can round to opposite sides of that boundary.
    assert max(box.x1 for box in ticks) - label.x0 <= 1 / 64
    assert label.x1 <= fig.fig.bbox.x1


def test_paper_linear_ticks_and_manual_positions(tmp_path, figures):
    from matplotlib.ticker import LogLocator

    layers = [_layer("scatter", {"x": "x", "y": "y", "c": "LogL"})]
    auto = _figure("auto", layers, style=("a4paper_2x1", "rectcmap"),
                   frame={"ax": {"xlim": [50, 3150], "ylim": [5.2, 0.8]}})
    manual = _figure("manual", layers, style=("a4paper_2x1", "rectcmap"), frame={
        "ax": {"xscale": "log", "ticks": {"y": {"positions": [1, 2], "labels": ["A", "B"]}}},
        "axc": {"ticks": {"y": {"positions": [-5, -1], "labels": ["low", "high"]}}},
    })
    assert _render(tmp_path, [auto, manual]) == 0
    ordinary, authored = figures
    ordinary.fig.canvas.draw()
    for axis in (ordinary.ax.xaxis, ordinary.ax.yaxis, ordinary.axc.yaxis):
        lo, hi = sorted(axis.get_view_interval())
        assert 4 <= sum(lo <= t <= hi for t in axis.get_majorticklocs()) <= 6
    assert isinstance(authored.ax.xaxis.get_major_locator(), LogLocator)
    for axis, positions, labels in ((authored.ax.yaxis, [1, 2], ["A", "B"]),
                                    (authored.axc.yaxis, [-5, -1], ["low", "high"])):
        np.testing.assert_array_equal(axis.get_majorticklocs(), positions)
        assert [label.get_text() for label in axis.get_ticklabels()] == labels


def test_default_dynesty_runplot_renders_alongside_parameter_scatter(tmp_path, figures):
    figs = [
        _figure("samples", [_layer("scatter", {"x": "x", "y": "y", "c": "LogL"})],
                style=("a4paper_2x1", "rectcmap")),
        {"name": "runplot", "style": ["a4paper_2x1", "dynesty_runplot"],
         "frame": {"ax1": {"ticks": {"y": {"positions": [0, 1], "labels": ["low", "high"]}}}}},
    ]

    assert _render(tmp_path, figs) == 0

    assert [figure.name for figure in figures] == ["samples", "runplot"]
    assert _png(tmp_path, "samples").is_file()
    assert _png(tmp_path, "runplot").is_file()
    runplot = figures[1]
    assert [t.get_text() for t in runplot.axes["ax1"].get_yticklabels()] == ["low", "high"]
    axis = runplot.axes["ax2"].yaxis
    lo, hi = sorted(axis.get_view_interval())
    assert 4 <= sum(lo <= t <= hi for t in axis.get_majorticklocs()) <= 6
    assert len(runplot.axes["ax1"].lines) > 0
    assert len(runplot.axes["ax3"].lines) > 0


def test_dynesty_runplot_ylabels_stay_inside_the_page(tmp_path, figures):
    figs = [{"name": "run", "style": ["a4paper_2x1", "dynesty_runplot"]}]

    assert _render(tmp_path, figs) == 0
    fig = figures[0]
    renderer = _drawn(fig)
    labels = [
        _extent(fig.axes[name].yaxis.label, renderer)
        for name in ("ax0", "ax1", "ax2", "ax3", "ax4")
        if fig.axes[name].yaxis.label.get_text()
    ]
    # `set_labels: false` in the card leaves the runtime to write them.
    assert labels
    assert min(box.x0 for box in labels) >= 0.0
