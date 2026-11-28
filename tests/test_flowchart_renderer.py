from __future__ import annotations

import json

import pytest

from jarvisplot import render_flowchart
from jarvisplot.flowchart import FlowchartRenderer, _ClassicGraph, render_flowchart_file


def test_multiple_output_files_branch_from_the_module():
    import matplotlib.pyplot as plt

    file_ids = ["file::Calc::output::first", "file::Calc::output::second"]
    single_id = "file::Other::output::only"
    scene = {
        "layers": [{"id": "layer", "nodes": ["Calc", *file_ids, "Other", single_id]}],
        "nodes": [
            {"id": "Calc", "kind": "module", "layer": "layer"},
            {"id": "Other", "kind": "module", "layer": "layer"},
            *({"id": file_id, "kind": "file", "role": "output_file", "layer": "layer"}
              for file_id in [*file_ids, single_id]),
        ],
        "edges": [
            *({"source": {"node": "Calc"}, "target": {"node": file_id}, "role": "fileflow"}
              for file_id in file_ids),
            {"source": {"node": "Other"}, "target": {"node": single_id}, "role": "fileflow"},
        ],
    }
    graph = _ClassicGraph(scene, {"classic": {}})
    graph.layout()
    fig, ax = plt.subplots()
    try:
        FlowchartRenderer(scene, {})._draw_classic_edges(ax, graph)
        for line, file_id in zip(ax.lines[:2], file_ids):
            module_x, module_y = graph.mains["Calc"]["pos"]
            assert (line.get_xdata()[0], line.get_ydata()[0]) == (module_x, module_y - 0.18)
            assert (line.get_xdata()[-1], line.get_ydata()[-1]) == graph.files[file_id]["pos"]
            assert line.get_ydata()[0] != line.get_ydata()[-1]
        assert len(set(ax.lines[2].get_ydata())) == 1
        assert ax.lines[2].get_ydata()[0] == graph.files[single_id]["pos"][1]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("counts", [(18, 4), (1, 1), (9, 0, 3)])
def test_output_file_variable_groups_have_separate_space(counts):
    file_ids = [f"file::Calc::output::file{i}" for i in range(len(counts))]
    variables = [[f"var::file{i}_{j}" for j in range(count)] for i, count in enumerate(counts)]
    scene = {
        "layers": [{"id": "layer", "nodes": ["Calc", *file_ids, "Next"]}],
        "nodes": [
            {"id": "Calc", "kind": "module", "layer": "layer"},
            {"id": "Next", "kind": "module", "layer": "layer"},
            *({"id": file_id, "kind": "file", "layer": "layer"} for file_id in file_ids),
            *({"id": var_id, "kind": "variable", "layer": "layer"}
              for group in variables for var_id in group),
        ],
        "edges": [
            *({"source": {"node": "Calc"}, "target": {"node": file_id}, "role": "fileflow"}
              for file_id in file_ids),
            *({"source": {"node": file_id}, "target": {"node": var_id}, "role": "fileflow"}
              for file_id, group in zip(file_ids, variables) for var_id in group),
        ],
    }
    graph = _ClassicGraph(scene, {"classic": {"group_gap": 0.1}})
    graph.layout()

    previous_y = None
    for file_id, group in zip(file_ids, variables):
        file_y = graph.files[file_id]["pos"][1]
        ys = [graph.variables[var_id]["pos"][1] for var_id in group]
        if ys:
            assert file_y == pytest.approx((ys[0] + ys[-1]) / 2)
            if previous_y is not None:
                assert previous_y - ys[0] >= graph.var_gap + 0.22 - 1e-9
            previous_y = ys[-1]
    file_ys = [graph.files[file_id]["pos"][1] for file_id in file_ids]
    assert all(a - b >= 0.65 - 1e-9 for a, b in zip(file_ys, file_ys[1:]))
    next_group_top = graph.mains["Next"]["pos"][1] + graph.mains["Next"]["height"] / 2
    assert min(file_ys + [graph.variables[v]["pos"][1] for group in variables for v in group]) > next_group_top


def test_render_flowchart_scene_with_selectionflow(tmp_path):
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "scene_id": "test_flowchart",
        "metadata": {"producer": "Jarvis-HEP"},
        "layers": [
            {"id": "layer_1", "index": 1, "label": "Parameters", "nodes": ["Parameters", "var::x"]},
            {"id": "layer_2", "index": 2, "label": "Selected", "nodes": ["SelectedModule", "var::y"]},
        ],
        "nodes": [
            {
                "id": "Parameters",
                "kind": "source",
                "role": "parameter_source",
                "label": "Parameters",
                "layer": "layer_1",
                "out_ports": [{"id": "x", "role": "parameter"}],
            },
            {
                "id": "var::x",
                "kind": "variable",
                "role": "parameter",
                "label": "x",
                "layer": "layer_1",
                "in_ports": [{"id": "in", "role": "parameter"}],
                "out_ports": [{"id": "out", "role": "parameter"}],
            },
            {
                "id": "SelectedModule",
                "kind": "module",
                "role": "operas",
                "label": "SelectedModule",
                "layer": "layer_2",
                "selection": {"expression": "x > 0", "variables": ["x"]},
                "in_ports": [{"id": "selection::x", "role": "selection", "label": "x"}],
                "out_ports": [{"id": "y", "role": "variable"}],
                "metadata": {"module_type": "Operas"},
            },
            {
                "id": "var::y",
                "kind": "variable",
                "role": "observable",
                "label": "y",
                "layer": "layer_2",
                "in_ports": [{"id": "in", "role": "observable"}],
                "out_ports": [{"id": "out", "role": "observable"}],
            },
        ],
        "edges": [
            {
                "source": {"node": "Parameters", "port": "x"},
                "target": {"node": "var::x", "port": "in"},
                "role": "parameterflow",
            },
            {
                "source": {"node": "var::x", "port": "out"},
                "target": {"node": "SelectedModule", "port": "selection::x"},
                "role": "selectionflow",
            },
            {
                "source": {"node": "SelectedModule", "port": "y"},
                "target": {"node": "var::y", "port": "in"},
                "role": "dataflow",
            },
        ],
    }

    scene_path = tmp_path / "flowchart.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")
    output_path = tmp_path / "flowchart.png"

    rendered = render_flowchart_file(str(scene_path), output_path=str(output_path))

    assert rendered == str(output_path)
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_render_flowchart_public_api_accepts_scene_mapping(tmp_path):
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "scene_id": "mapping_api",
        "layers": [{"id": "layer_1", "index": 1, "label": "Parameters", "nodes": ["Parameters"]}],
        "nodes": [
            {
                "id": "Parameters",
                "kind": "source",
                "role": "parameter_source",
                "label": "Parameters",
                "layer": "layer_1",
                "out_ports": [],
            }
        ],
        "edges": [],
    }
    output_path = tmp_path / "mapping_api.png"

    rendered = render_flowchart(scene, output_path=output_path)

    assert rendered == str(output_path)
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_flowchart_figure_size_is_not_capped_and_large_pages_warn():
    from types import SimpleNamespace

    from jarvisplot.flowchart import load_flowchart_card

    card = load_flowchart_card()
    assert "max_width" not in card["classic"]
    assert "max_height" not in card["classic"]
    graph = _ClassicGraph({"layers": [], "nodes": [], "edges": []}, card)
    graph.xlim = (0.0, 35.35)
    graph.ylim = (0.0, 447.17)
    width, height = graph.figure_size()
    assert width == pytest.approx(35.35 / 1.25)
    assert height == pytest.approx(447.17 / 1.25)

    messages: list[str] = []
    renderer = FlowchartRenderer(
        {"layers": [], "nodes": [], "edges": []},
        card,
        logger=SimpleNamespace(warning=messages.append),
    )
    renderer._warn_if_figure_is_large(width, height)
    assert len(messages) == 1
    assert f"{width:.2f} x {height:.2f} in" in messages[0]
    messages.clear()
    renderer._warn_if_figure_is_large(10.0, 6.0)
    assert messages == []


def test_flowchart_icons_keep_axes_aspect_auto():
    from PIL import Image
    import matplotlib.pyplot as plt

    from jarvisplot.flowchart import load_flowchart_card

    var_ids = [f"var::v{i}" for i in range(40)]
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "layers": [{"id": "layer_1", "index": 1, "nodes": ["Calc", *var_ids]}],
        "nodes": [
            {
                "id": "Calc",
                "kind": "module",
                "role": "operas",
                "label": "Calc",
                "layer": "layer_1",
                "metadata": {"module_type": "Operas"},
            },
            *(
                {"id": var_id, "kind": "variable", "role": "observable", "label": var_id, "layer": "layer_1"}
                for var_id in var_ids
            ),
        ],
        "edges": [
            {"source": {"node": "Calc"}, "target": {"node": var_id}, "role": "dataflow"}
            for var_id in var_ids
        ],
    }
    card = load_flowchart_card()
    graph = _ClassicGraph(scene, card)
    graph.layout()
    renderer = FlowchartRenderer(scene, card)
    fig, ax = plt.subplots(figsize=graph.figure_size())
    try:
        ax.set_axis_off()
        ax.set_xlim(graph.xlim)
        ax.set_ylim(graph.ylim)
        renderer._classic_logo_y = graph.logo_y
        renderer._draw_classic_logo(ax, Image)
        renderer._draw_classic_nodes(ax, graph, Image)
        icon_axes = [artist for artist in fig.axes if artist is not ax]
        assert icon_axes
        fig.canvas.draw()
        assert ax.get_aspect() == "auto"
        assert ax.get_position().width > 0.5
        _, y_data0 = ax.transData.transform((0.0, 0.0))
        _, y_data1 = ax.transData.transform((0.0, 0.5))
        crushed_height = abs(y_data1 - y_data0)
        for icon_ax in icon_axes:
            image = icon_ax.images[0]
            image_height, image_width = image.get_array().shape[:2]
            assert icon_ax.get_xlim() == pytest.approx((0.0, image_width))
            assert icon_ax.get_ylim() == pytest.approx((image_height, 0.0))
            assert image.get_interpolation() == "none"
            assert image.get_extent() == pytest.approx((0.0, image_width, image_height, 0.0))
            bbox = icon_ax.get_window_extent()
            assert bbox.height == pytest.approx(bbox.width * image_height / image_width, rel=0.02)
            assert bbox.height > crushed_height * 1.5
    finally:
        plt.close(fig)


def test_flowchart_synthesizes_missing_bridge_for_cross_layer_file_input():
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "layers": [
            {"id": "layer_1", "index": 1, "nodes": ["Parameters", "var::x"]},
            {"id": "layer_2", "index": 2, "nodes": ["FirstModule", "file::FirstModule::input::first_input"]},
            {"id": "layer_3", "index": 3, "nodes": ["SecondModule", "file::SecondModule::input::second_input"]},
        ],
        "nodes": [
            {"id": "Parameters", "kind": "source", "label": "Parameters", "layer": "layer_1"},
            {"id": "var::x", "kind": "variable", "role": "parameter", "label": "x", "layer": "layer_1"},
            {"id": "FirstModule", "kind": "module", "label": "FirstModule", "layer": "layer_2"},
            {
                "id": "file::FirstModule::input::first_input",
                "kind": "file",
                "role": "input_file",
                "label": "first_input",
                "layer": "layer_2",
            },
            {"id": "SecondModule", "kind": "module", "label": "SecondModule", "layer": "layer_3"},
            {
                "id": "file::SecondModule::input::second_input",
                "kind": "file",
                "role": "input_file",
                "label": "second_input",
                "layer": "layer_3",
            },
        ],
        "edges": [
            {"source": {"node": "Parameters", "port": "x"}, "target": {"node": "var::x", "port": "in"}, "role": "parameterflow"},
            {
                "source": {"node": "var::x", "port": "out"},
                "target": {"node": "file::FirstModule::input::first_input", "port": "in"},
                "role": "fileflow",
                "metadata": {"variable": "x"},
            },
            {
                "source": {"node": "var::x", "port": "out"},
                "target": {"node": "file::SecondModule::input::second_input", "port": "in"},
                "role": "fileflow",
                "metadata": {"variable": "x"},
            },
        ],
    }

    graph = _ClassicGraph(
        scene,
        {"classic": {"synthesize_missing_bridges": True, "bridge_y_offset": 0.6}},
    )

    bridge_id = "bridge::x::L2"
    assert bridge_id in graph.nodes
    assert any(
        edge["role"] == "bridgeflow"
        and edge["source"]["node"] == "var::x"
        and edge["target"]["node"] == bridge_id
        for edge in graph.edges
    )
    assert any(
        edge["role"] == "fileflow"
        and edge["source"]["node"] == bridge_id
        and edge["target"]["node"] == "file::SecondModule::input::second_input"
        for edge in graph.edges
    )
    assert not any(
        edge["role"] == "fileflow"
        and edge["source"]["node"] == "var::x"
        and edge["target"]["node"] == "file::SecondModule::input::second_input"
        for edge in graph.edges
    )

    graph.layout()
    module_top = graph.mains["FirstModule"]["pos"][1] + graph.module_icon_size / 2.0
    bridge_y = graph.bridges[bridge_id]["pos"][1]
    assert abs(bridge_y - module_top - 0.6) < 1e-9


def test_flowchart_orders_bridge_chain_by_previous_layer_y_position():
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "layers": [
            {"id": "layer_1", "index": 1, "nodes": ["Parameters", "var::top", "var::bottom"]},
            {"id": "layer_2", "index": 2, "nodes": []},
            {"id": "layer_3", "index": 3, "nodes": []},
            {
                "id": "layer_4",
                "index": 4,
                "nodes": ["FinalModule", "file::FinalModule::input::final_input"],
            },
        ],
        "nodes": [
            {"id": "Parameters", "kind": "source", "label": "Parameters", "layer": "layer_1"},
            {"id": "var::top", "kind": "variable", "role": "parameter", "label": "top", "layer": "layer_1"},
            {"id": "var::bottom", "kind": "variable", "role": "parameter", "label": "bottom", "layer": "layer_1"},
            {"id": "FinalModule", "kind": "module", "label": "FinalModule", "layer": "layer_4"},
            {
                "id": "file::FinalModule::input::final_input",
                "kind": "file",
                "role": "input_file",
                "label": "final_input",
                "layer": "layer_4",
            },
        ],
        "edges": [
            {"source": {"node": "Parameters", "port": "top"}, "target": {"node": "var::top", "port": "in"}, "role": "parameterflow"},
            {"source": {"node": "Parameters", "port": "bottom"}, "target": {"node": "var::bottom", "port": "in"}, "role": "parameterflow"},
            {
                "source": {"node": "var::bottom", "port": "out"},
                "target": {"node": "file::FinalModule::input::final_input", "port": "in"},
                "role": "fileflow",
                "metadata": {"variable": "bottom"},
            },
            {
                "source": {"node": "var::top", "port": "out"},
                "target": {"node": "file::FinalModule::input::final_input", "port": "in"},
                "role": "fileflow",
                "metadata": {"variable": "top"},
            },
        ],
    }

    graph = _ClassicGraph(scene, {"classic": {"synthesize_missing_bridges": True}})
    graph.layout()

    layer_2_bridges = graph._standalone_bridges("layer_2")
    layer_3_bridges = graph._standalone_bridges("layer_3")
    assert layer_2_bridges == ["bridge::top::L2", "bridge::bottom::L2"]
    assert layer_3_bridges == ["bridge::top::L3", "bridge::bottom::L3"]
    assert graph.bridges["bridge::top::L3"]["pos"][1] > graph.bridges["bridge::bottom::L3"]["pos"][1]


def test_flowchart_uses_triangle_for_file_output_variables():
    scene = {
        "schema": "jarvisplot.scene/v1",
        "scene_type": "flowchart",
        "layers": [{"id": "layer_1", "index": 1, "nodes": ["Calc", "file::Calc::output::result", "var::result"]}],
        "nodes": [
            {"id": "Calc", "kind": "module", "label": "Calc", "layer": "layer_1"},
            {"id": "file::Calc::output::result", "kind": "file", "role": "output_file", "label": "result", "layer": "layer_1"},
            {"id": "var::result", "kind": "variable", "role": "observable", "label": "result", "layer": "layer_1"},
        ],
        "edges": [
            {"source": {"node": "Calc", "port": "result"}, "target": {"node": "file::Calc::output::result", "port": "in"}, "role": "fileflow"},
            {"source": {"node": "file::Calc::output::result", "port": "out"}, "target": {"node": "var::result", "port": "in"}, "role": "fileflow"},
        ],
    }

    graph = _ClassicGraph(scene, {"classic": {}})
    graph.layout()

    assert graph.variables["var::result"]["marker_style"] == "<"
    assert graph.variables["var::result"]["marker_dx"] == 0.04
    assert graph.anchor("var::result", "in", "fileflow") == (
        graph.variables["var::result"]["pos"][0]
        - graph.variables["var::result"]["width"]
        - 0.1
        + 0.04,
        graph.variables["var::result"]["pos"][1],
    )
