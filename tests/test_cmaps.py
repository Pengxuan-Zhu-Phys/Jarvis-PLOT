from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

from jarvisplot.utils import cmaps


COLORMAPS_JSON = (
    Path(__file__).resolve().parents[1]
    / "jarvisplot"
    / "cards"
    / "colors"
    / "colormaps.json"
)


@pytest.fixture
def custom_map(tmp_path):
    name = "jarvis_test_repeat_registration"
    path = tmp_path / "colormaps.json"
    def write(colors):
        path.write_text(json.dumps({"name": name, "colors": colors}), encoding="utf-8")
    write(["red", "blue"])
    yield name, path, write
    for registered in (name, name + "_r"):
        if registered in mpl.colormaps:
            mpl.colormaps.unregister(registered)


def test_identical_registration_is_quiet_and_keeps_special_colors(custom_map):
    name, path, _ = custom_map
    first = cmaps.register_from_json(path, force=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        second = cmaps.register_from_json(path, force=True)
    assert second == first
    assert not second["failed"]
    assert mpl.colors.to_hex(mpl.colormaps[name](0)) == "#ff0000"
    # Equality includes exceptional colors; a modified registry entry must be
    # restored by the next load even though the JSON file has not changed.
    changed = mpl.colormaps[name].with_extremes(bad="lime")
    with pytest.warns(UserWarning, match="Overwriting the cmap"):
        mpl.colormaps.register(changed, name=name, force=True)
    with pytest.warns(UserWarning, match="Overwriting the cmap"):
        cmaps.register_from_json(path, force=True)
    assert mpl.colormaps[name].get_bad()[3] == 0.0


def test_changed_definition_still_replaces_colors_and_reverse(custom_map):
    name, path, write = custom_map
    cmaps.register_from_json(path, force=True)
    write(["green", "yellow"])
    with pytest.warns(UserWarning, match="Overwriting the cmap"):
        summary = cmaps.register_from_json(path, force=True)
    assert not summary["failed"]
    assert mpl.colors.to_hex(mpl.colormaps[name](0)) == "#008000"
    assert mpl.colors.to_hex(mpl.colormaps[name + "_r"](0)) == "#ffff00"


def test_force_false_keeps_existing_definition(custom_map):
    name, path, write = custom_map
    cmaps.register_from_json(path, force=True)
    write(["green", "yellow"])
    summary = cmaps.register_from_json(path, force=False)
    assert name in summary["failed"]
    assert mpl.colors.to_hex(mpl.colormaps[name](0)) == "#ff0000"


def test_official_tab5_is_registered_as_five_discrete_tab10_colors():
    summary = cmaps.register_from_json(COLORMAPS_JSON, force=True)

    assert "tab5" in summary["registered"]
    assert "tab5_r" in summary["registered"]

    tab5 = mpl.colormaps["tab5"]
    assert tab5.N == 5
    assert [mpl.colors.to_hex(tab5(i), keep_alpha=False) for i in range(tab5.N)] == [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
    ]

    spec = next(
        item
        for item in json.loads(COLORMAPS_JSON.read_text(encoding="utf-8"))["colormaps"]
        if item["name"] == "tab5"
    )
    assert spec["type"] == "listed"
    assert len(spec["colors"]) == 5


def test_jpurples_matches_purples_style_with_a_pure_white_zero_endpoint():
    summary = cmaps.register_from_json(COLORMAPS_JSON, force=True)

    assert "Jpurples" in summary["registered"]
    assert "Jpurples_r" in summary["registered"]

    jpurples = mpl.colormaps["Jpurples"]
    purples = mpl.colormaps["Purples"]

    assert mpl.colors.to_hex(jpurples(0.0), keep_alpha=False) == "#ffffff"
    for value in (0.125, 0.25, 0.5, 0.75, 1.0):
        assert np.allclose(jpurples(value), purples(value), atol=1 / 255)
