"""Review findings reproduced through the public check and render components."""
from __future__ import annotations

import json
import logging
from unittest import mock

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from jarvisplot.data_loader import DataSet
from jarvisplot.dryrun_runtime import dryrun_config
from jarvisplot.validation import validate_config
from jarvisplot.Figure.adapters_rect import StdAxesAdapter
from jarvisplot.Figure.preprocessor_runtime import add_column
from jarvisplot.utils.expression import eval_dataframe_expression


def _scene(dataset, coordinates):
    return {"DataSet": [dataset], "Figures": [{"name": "f", "style": ["a4paper_2x1", "rect"],
        "layers": [{"name": "points", "axes": "ax", "method": "scatter",
                    "data": [{"source": dataset["name"]}], "coordinates": coordinates}]}]}


def test_pcolor_accepts_coordinate_keywords():
    fig, ax = plt.subplots()
    try:
        adapter = StdAxesAdapter(ax)
        artist = adapter.pcolor(x=np.array([0, 1, 0, 1]), y=np.array([0, 0, 1, 1]),
                                z=np.array([1, 2, 3, 4]), bin=2)
        assert len(artist.get_array()) > 0
    finally:
        plt.close(fig)


def test_add_column_fillna_replaces_missing_results():
    frame = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    result = add_column(frame, {"name": "z", "expr": "x * 2", "fillna": -1}, logging.getLogger(__name__))
    np.testing.assert_allclose(result.z, [2, -1, 6])
    assert np.isnan(frame.x.iloc[1])


def test_path_list_loads_all_csvs_and_doctor_checks_them(tmp_path):
    (tmp_path / "one.csv").write_text("x,y\n1,2\n")
    (tmp_path / "two.csv").write_text("x,y\n3,4\n")
    spec = {"name": "s", "type": "csv", "path": ["one.csv", "two.csv"]}
    loader = DataSet()
    loader.logger = logging.getLogger(__name__)
    loader.setinfo(spec, rootpath=str(tmp_path), eager=True)
    assert loader.get_data().x.tolist() == [1, 3]
    scene = _scene(spec, {"x": {"expr": "x"}, "y": {"expr": "y"}})
    report, bag = dryrun_config(scene, base_dir=str(tmp_path))
    assert bag.ok, list(bag)
    assert report["datasets"]["s"]["rows"] == 2
    assert not any(item.code == "JP-DAT-004" for item in bag)


def test_hdf5_doctor_uses_renderer_rename_and_isvalid(tmp_path):
    path = tmp_path / "scan.h5"
    with h5py.File(path, "w") as handle:
        for key, values in {"x": [1., 2., 3.], "y": [4., 5., 6.],
                            "x_isvalid": [1, 0, 1], "y_isvalid": [1, 1, 1]}.items():
            handle[f"scan/{key}"] = values
    spec = {"name": "s", "type": "hdf5", "dataset": "scan", "path": path.name,
            "columns": {"rename": [{"source": "x", "target": "mass"}]}}
    config = _scene(spec, {"x": {"expr": "mass"}, "y": {"expr": "y * 2"}})
    report, bag = dryrun_config(config, base_dir=str(tmp_path))
    assert bag.ok, list(bag)
    assert report["datasets"]["s"]["rows"] == 2
    assert report["datasets"]["s"]["path"] == str(path)
    assert report["layers"][0]["n_points"] == 2
    assert not any(item.code in {"JP-VIZ-001", "JP-VIZ-003"} for item in bag)


def test_hdf5_leaf_alias_requires_an_unambiguous_path():
    assert eval_dataframe_expression(pd.DataFrame({"scan/y": [2, 3]}), "y * 2").tolist() == [4, 6]
    assert eval_dataframe_expression(pd.DataFrame({"scan/array:y": [2, 3]}), "y * 2").tolist() == [4, 6]
    with pytest.raises(NameError):
        eval_dataframe_expression(pd.DataFrame({"scan/y": [2], "other/y": [3]}), "y * 2")


def test_literal_coordinates_are_not_reported_as_empty():
    config = {"Figures": [{"name": "literal", "style": ["a4paper_2x1", "rect"], "layers": [
        {"name": "line", "axes": "ax", "method": "plot", "coordinates": {"x": [0, 1], "y": [1, 2]}}
    ]}]}
    report, bag = dryrun_config(config)
    assert report["layers"][0]["n_points"] == 2
    assert not any(item.code == "JP-VIZ-001" for item in bag)


def test_doctor_loads_function_expressions(tmp_path):
    (tmp_path / "points.csv").write_text("x,y\n0,0\n1,2\n2,4\n")
    config = _scene({"name": "s", "type": "csv", "path": "points.csv"},
                    {"x": {"expr": "x"}, "y": {"expr": "f_cut(x)"}})
    config["Functions"] = [{"name": "f_cut", "source": {"type": "csv", "path": "points.csv", "x": "x", "y": "y"},
                           "method": "interp1d", "options": {"kind": "linear", "bounds": "clamp"}}]
    report, bag = dryrun_config(config, base_dir=str(tmp_path))
    assert report["layers"][0]["n_points"] == 3
    assert not any(item.code == "JP-VIZ-003" for item in bag)


def test_style_without_axes_fails_validation():
    config = {"Figures": [{"name": "empty", "style": ["test", "empty"], "layers": []}]}
    with mock.patch("jarvisplot.core_assets.load_styles", return_value={"test": {"empty": {"Frame": {}, "Style": {}}}}):
        assert any(item.code == "JP-VIZ-000" for item in validate_config(config))


def test_doctor_does_not_duplicate_missing_path(tmp_path, capsys):
    from jarvisplot.client import main
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(_scene({"name": "s", "type": "csv", "path": "missing.csv"},
                    {"x": {"expr": "x"}, "y": {"expr": "y"}})))
    assert main(["doctor", str(path), "--json"]) != 0
    result = json.loads(capsys.readouterr().out)
    assert sum(item["code"] == "JP-DAT-004" for item in result["diagnostics"]) == 1


def test_voronoif_boundary_does_not_use_the_default_cycle_colour():
    from matplotlib.colors import to_rgba
    rng = np.random.default_rng(12)
    points = rng.uniform(.05, .95, (100, 2))
    fig, ax = plt.subplots()
    try:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        adapter = StdAxesAdapter(ax)
        adapter.voronoif(x=points[:, 0], y=points[:, 1], where=points[:, 0] < .5,
                         facecolor="none", edgecolor="red", hatch="///")
        assert ax.patches
        for patch in ax.patches:
            colour = patch.get_facecolor()
            assert colour[3] == 0 or colour == to_rgba("red")
    finally:
        plt.close(fig)


@pytest.mark.parametrize("agent_output", ["invalid", {"max_cells": 0}, {"format": "png"}])
def test_output_agent_output_is_already_validated(agent_output):
    bag = validate_config({"output": {"agent_output": agent_output}, "DataSet": [], "Figures": []})
    assert not bag.ok
    assert any("agent_output" in item.path for item in bag)


def test_path_list_projection_uses_union_headers_and_resets_with_file_setter(tmp_path):
    (tmp_path / "one.csv").write_text("x,unused\n1,0\n")
    (tmp_path / "two.csv").write_text("x,y\n2,3\n")
    loader = DataSet()
    loader.logger = logging.getLogger(__name__)
    loader.setinfo({"name": "s", "type": "csv", "path": ["one.csv", "two.csv"]}, rootpath=tmp_path)
    loader.set_required_columns({"x", "y"})
    frame = loader.get_data()
    assert set(frame.columns) == {"x", "y"}
    assert frame.y.iloc[1] == 3
    loader.release()
    loader.file = str(tmp_path / "one.csv")
    loader.set_required_columns(None)
    assert len(loader.get_data()) == 1
