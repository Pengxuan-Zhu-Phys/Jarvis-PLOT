"""Cross-check the rendered data across loaders, projections and cache states."""

import json
from types import SimpleNamespace

import h5py
import pytest
import yaml

from jarvisplot.client import main
from jarvisplot.Figure.correlation_runtime import pearson_pvalues


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setenv("JP_DATASET_COLUMN_PRUNE", "1")
    (tmp_path / "data.csv").write_text("x,t,y\n0,2,True\n1,3,False\n2,1,True\n")
    ds = dict(name="s", type="csv", path="data.csv")
    block = dict(source="s")
    layer = dict(
        name="series",
        axes="ax",
        method="plot",
        data=[block],
        coordinates={"x": {"expr": "x"}, "y": {"expr": "t"}},
    )
    fig = dict(name="f", style=["a4paper_2x1", "rect"], layers=[layer])
    config = dict(version="0.3", DataSet=[ds], Figures=[fig], output={"dpi": 72})
    card = tmp_path / "scene.yaml"

    def call(*args):
        card.write_text(yaml.safe_dump(config))
        return main([str(card) if token == "scene.yaml" else token for token in args])

    def render(*flags):
        assert call("scene.yaml", "--report", *flags) == 0
        return json.loads(card.with_suffix(".render-report.json").read_text())[
            "figures"
        ][0]["layers"][0]

    return SimpleNamespace(
        tmp_path=tmp_path,
        ds=ds,
        block=block,
        layer=layer,
        fig=fig,
        config=config,
        call=call,
        render=render,
    )


@pytest.mark.parametrize("scope", ["dataset", "layer", "shared"])
def test_lookup_csv_invalidates_derived_values(scene, scope):
    s = scene
    s.config["Functions"] = [
        dict(
            name="f_cut",
            method="interp1d",
            source=dict(type="csv", path="points.csv", x="x", y="y"),
            options=dict(kind="linear", bounds="clamp"),
        )
    ]
    if scope == "shared":
        s.layer["share_data"] = "derived"
    owner = s.ds if scope == "dataset" else s.block
    owner["transform"] = [{"add_column": {"name": "z", "expr": "f_cut(x)"}}]
    s.layer["coordinates"]["y"]["expr"] = "z"
    table = s.tmp_path / "points.csv"
    table.write_text("x,y\n0,0\n1,2\n2,4\n")
    assert s.render()["data_bbox"][-1] == 4
    table.write_text("x,y\n0,0\n1,12\n2,0\n")
    warm = s.render()["data_bbox"][-1]
    rebuilt = s.render("--rebuild-cache")["data_bbox"][-1]
    assert rebuilt == 12
    assert warm == rebuilt


def test_pruning_preserves_disjoint_csv_rows(scene, monkeypatch):
    s = scene
    (s.tmp_path / "other.csv").write_text("w\n7\n8\n")
    s.ds["path"] = ["data.csv", "other.csv"]
    s.ds["transform"] = [
        {"add_column": dict(name=k, expr=k, fillna=v)} for k, v in [("x", 4), ("t", -2)]
    ]
    pruned = s.render()
    monkeypatch.setenv("JP_DATASET_COLUMN_PRUNE", "0")
    full = s.render("--rebuild-cache")
    assert full["n_points"] == 5
    assert pruned["n_points"] == full["n_points"]


def test_failed_overwrite_cannot_draw_original_column_as_success(scene):
    scene.block["transform"] = [{"add_column": dict(name="t", expr="missing + 1")}]
    assert scene.call("doctor", "scene.yaml", "--json") != 0
    result = scene.call("scene.yaml", "--report")
    assert result == 1
    report = json.loads((scene.tmp_path / "scene.render-report.json").read_text())
    assert report["failures"] == ["f"]
    assert not (scene.tmp_path / "plots/f.png").exists()


def test_boolean_column_is_not_a_truth_literal(scene):
    scene.block["transform"] = [{"filter": "y"}]
    assert scene.render()["n_points"] == 2


def hdf_input(s, targets):
    with h5py.File(s.tmp_path / "scan.h5", "w") as f:
        g = f.create_group("scan")
        g["a"], g["b"], g["c"] = [1.0, 2.0, 3.0], [31.0, 22.0, 13.0], [7.0, 8.0, 9.0]
    s.ds.update(
        type="hdf5",
        path="scan.h5",
        dataset="scan",
        columns={"rename": [dict(source=k, target=v) for k, v in zip("abc", targets)]},
    )


def test_hdf_render_ledger_matches_doctor(scene, capsys):
    hdf_input(scene, "xbt")
    r = scene.call("doctor", "scene.yaml", "--json")
    assert r == 0
    assert (
        json.loads(capsys.readouterr().out)["data"]["dryrun"]["layers"][0]["n_points"]
        == 3
    )
    assert scene.render()["n_points"] == 3


def test_hdf_conflicting_rename_rejected(scene):
    hdf_input(scene, "xxt")
    assert scene.call("doctor", "scene.yaml", "--json") != 0
    assert scene.call("scene.yaml") == 2


def test_web_row_ids_remain_lexical_after_plot_cache_hit(scene):
    s = scene
    (s.tmp_path / "data.csv").write_text("x,t,run_id\n0,2,001\n1,3,002\n2,1,003\n")
    s.layer["coordinates"]["y"]["expr"] = "t + 0 * run_id"
    s.render()
    s.fig["style"] = ["web1x1", "rect"]
    s.layer.update(
        method="scatter", interaction={"accessible": True}, style={"marker": "o"}
    )
    s.layer["coordinates"].update(y={"expr": "t"}, id={"expr": "run_id"})
    s.config["output"] = dict(formats=["svg"], interaction=True)

    def ids(*args):
        s.render(*args)
        payload = json.loads((s.tmp_path / "plots/f.interaction.json").read_text())
        return [m["row_id"] for m in payload["marks"]]

    warm = ids()
    fresh = ids("--rebuild-cache")
    assert fresh == ["001", "002", "003"]
    assert warm == fresh


@pytest.mark.parametrize(
    "kind, filename", [("to_csv", "saved.csv"), ("to_parquet", "saved.parquet")]
)
def test_dataset_export_runs_on_cache_hit(scene, kind, filename):
    scene.ds["transform"] = [{kind: filename}]
    scene.render()
    path = scene.tmp_path / filename
    path.unlink()
    scene.render()
    assert path.stat().st_size > 0


def test_perfect_pearson_pairs_independent_of_other_pairs():
    assert list(pearson_pvalues([1.0, -1.0], [5, 5])) == [0.0, 0.0]
