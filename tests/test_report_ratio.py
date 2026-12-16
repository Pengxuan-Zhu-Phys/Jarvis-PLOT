"""A live, true-size rectRatio specimen in the regular report pipeline."""

import json
import shutil

import fitz
import pytest

from jarvisplot.report.api import build_report, prepare
from jarvisplot.report.diagnostics import ReportFailure
from jarvisplot.report.resources import fixture_root
from jarvisplot.report.ratio_grid import _extent, _span, load_ratio


@pytest.fixture
def report(tmp_path):
    root = tmp_path / "cards"
    shutil.copytree(fixture_root(), root)
    return root / "rectRatio" / "report.json"


def _edit_card(report, mutate):
    path = report.with_name("rectRatio.json")
    card = json.loads(path.read_text())
    mutate(card)
    path.write_text(json.dumps(card))


def _positions(output):
    with fitz.open(output / "JarvisPLOT-Flow-Print.pdf") as doc:
        assert len(doc) == 1
        page = doc[0]
        assert (page.rect.width, page.rect.height) == pytest.approx(
            (210 * 72 / 25.4, 297 * 72 / 25.4), abs=0.001
        )
        legends = page.search_for("Simulated data")
        assert len(legends) == 2
        assert legends[1].x0 - legends[0].x0 == pytest.approx(258, abs=0.001)
        assert legends[1].y0 == pytest.approx(legends[0].y0)
        labels = page.search_for("Events / 2 GeV")
        assert len(labels) == 2 and all(box.height > box.width for box in labels)
        return [box.x0 for box in legends]


def test_live_ratio_card(report, tmp_path):
    plan = prepare(report)
    figures = [b for b in plan.blocks if b.type == "figure"]
    assert [(f.x, f.w, f.h) for f in figures] == [(0, 255, 195), (258, 255, 195)]
    assert figures[0].y == figures[1].y
    out = tmp_path / "out"
    build_report(report, out, both=True)
    before = _positions(out)
    images = sorted((out / "figures").glob("*.png"))
    assert len(images) == 2
    original = [p.read_bytes() for p in images]
    assert original[0] != original[1]
    for p in images:
        image = fitz.Pixmap(str(p))
        assert (image.width, image.height) == (1020, 780)
    md = (out / "report.md").read_text()
    assert "C0.7 R0.4 | 4C7 × 3R2" in md and "C0.7 R4.0 | 4C7 × 1R1" in md
    assert "AX01 +(24, 1) | 2C1 × 1R3" in md
    _edit_card(report, lambda c: c["components"]["LG01"].update(x=23))
    build_report(report, out, both=True)
    assert _positions(out) == pytest.approx([x - 5 for x in before], abs=0.001)
    assert all(p.read_bytes() != data for p, data in zip(images, original))
    assert "AX01 +(23, 1) | 2C1 × 1R3" in (out / "report.md").read_text()
    saved = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    _edit_card(report, lambda c: c["appearance"]["title"].update(size=34))
    with pytest.raises(ReportFailure, match="FT01"):
        build_report(report, out, both=True)
    assert all(p.read_bytes() == data for p, data in saved.items())


@pytest.mark.parametrize(
    "edit,code",
    [
        (lambda c: c["components"]["RA01"].update(x=7.5), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["AX01"].update(x="C0.9"), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["RA01"].update(y="R1.7"), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["FT01"].update(y="C0.0"), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["LI01"].update(x="C0.0"), "REPORT_INVALID_FIELD"),
        (
            lambda c: c["components"]["LT02"].update(parent="LI01"),
            "REPORT_INVALID_FIELD",
        ),
        (lambda c: c["components"]["LT02"].update(x=2), "REPORT_FIGURE_LAYOUT"),
        (lambda c: c["components"]["LS02"].update(w="0C2"), "REPORT_FIGURE_LAYOUT"),
        (lambda c: c["components"]["BR01"].update(w="0C8"), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["BR01"].update(h="0C3"), "REPORT_INVALID_FIELD"),
        (lambda c: c["components"]["BR01"].update(h="0R0"), "REPORT_FIGURE_LAYOUT"),
        (lambda c: c["components"]["BR01"].update(h="0R3G"), "REPORT_FIGURE_LAYOUT"),
        (lambda c: c["components"]["LI01"].update(x=2), "REPORT_FIGURE_LAYOUT"),
        (lambda c: c["components"]["LG01"].update(x=11), "REPORT_FIGURE_LAYOUT"),
        (
            lambda c: c["appearance"]["colors"].update(text="invalid"),
            "REPORT_INVALID_FIELD",
        ),
    ],
)
def test_bad_ratio_card(report, edit, code):
    _edit_card(report, edit)
    with pytest.raises(ReportFailure) as failure:
        prepare(report)
    assert failure.value.diagnostics[0].code == code
    assert failure.value.diagnostics[0].source.endswith("rectRatio.json")


def test_ratio_card_is_relative_to_report(report):
    raw = json.loads(report.read_text())
    raw["sources"]["final"]["card"] = "../a4-frame.json"
    report.write_text(json.dumps(raw))
    with pytest.raises(ReportFailure) as failure:
        prepare(report)
    assert failure.value.diagnostics[0].code == "REPORT_PATH"


def test_module_edges_and_gutter_steps():
    assert _span("C0.0", 8, 8, 5, 3) == (0, 40)
    assert _span("C0.8", 1, 8, 5, 3) == (40, 3)
    assert _span("C1.0", 8, 8, 5, 3) == (43, 40)
    assert _span("C0.7", 3, 8, 5, 3) == (35, 13)
    assert _span("R0.6", 1, 6, 5, 3) == (30, 3)
    assert _span("R1.1", 1, 6, 5, 3) == (38, 5)
    assert _span("R3.6", 1, 6, 5, 3) == (129, 3)
    assert _span("R4.0", 8, 6, 5, 3) == (132, 38)


def test_grid_identifiers_and_local_coordinates(report):
    from collections import Counter
    from jarvisplot.report.boxes import measure_ink, overlaps
    from jarvisplot.report.ops import TextOp

    plan = prepare(report)
    artwork, grid = [
        block.measured.operations for block in plan.blocks if block.type == "figure"
    ]
    assert not any(op.role == "cid" for op in artwork)
    tags = [op for op in grid if op.role == "cid"]
    ids = json.loads(report.with_name("rectRatio.json").read_text())["components"]
    assert Counter(k for op in tags for k in op.text.split()) == Counter(ids.keys())
    ink, _, error = measure_ink(grid, plan.fonts)
    assert error is None
    text = [p for p in ink if isinstance(p.operation, TextOp)]
    for tag in [p for p in text if p.role == "cid"]:
        assert not any(
            overlaps(tag.raw, other.raw) for other in text if other is not tag
        )
    tables = [block for block in plan.document.tree if block.cid == "CL02"][0]
    positions = {
        row[0][:4]: row[1]
        for group in tables.children
        for block in group
        if block.type == "table"
        for row in block.rows
    }
    assert positions["LI02"] == "LG01 +(0, 3)"
    assert positions["CR01"] == "BR01 +(3, 0)"
    assert positions["RA01"] == "C0.7 R4.0"

    assert positions["LT02"] == "LI02 +(3, 0)"
    assert positions["YT01"] == "YG01 +(4, 1)"
    assert positions.keys() == ids.keys()


def test_cell_sizes_and_gutters():
    assert _extent(9, "C", 8, None) == (9, "1C1")
    assert _extent(12, "C", 8, None) == (12, "1C4")
    assert _extent(9, "R", 6, None) == (9, "1R3")
    assert _extent("1C1", "C", 8, 0) == (10, "1C1")
    assert _extent("1C4", "C", 8, 0) == (13, "1C4")
    assert _extent("0C0G", "C", 8, 8) == (1, "0C0G")
    for mark, cells in (("C", 8), ("R", 6)):
        for phase in [None, *range(cells + 1)]:
            for steps in range(1, 54):
                _, name = _extent(steps, mark, cells, phase)
                assert _extent(name, mark, cells, phase) == (steps, name)


def test_group_transforms_and_order(report):
    frame = prepare(report).frame
    path = report.with_name("rectRatio.json")
    before = load_ratio(path, frame)
    assert before.sizes["FG01"] == "6C0 × 6R0"
    assert before.sizes["YG01"] == "0C5 × 3R3G"
    assert before.slots["YG01"].bottom == before.slots["RA01"].y == 132
    assert before.slots["LG01"].x == 149
    assert before.slots["LT02"].x == before.slots["LI02"].x + 15
    assert before.slots["LI02"].y == before.slots["LG01"].y + 3 + 15

    def move(card):
        components = card["components"]
        components["LG01"]["x"] = 23
        components["LI01"]["y"], components["LI03"]["y"] = 6, 0
        components["FG01"].update(w=53, h=41)
        card["components"] = dict(reversed(components.items()))

    _edit_card(report, move)
    after = load_ratio(path, frame)
    assert after.sizes == before.sizes
    for cid, b in before.slots.items():
        box = after.slots[cid]
        assert box.x == b.x - (5 if cid.startswith("L") else 0)
        delta = {"01": 30, "03": -30}.get(cid[2:], 0)
        assert box.y == b.y + (delta if cid[:2] in ("LI", "LS", "LT") else 0)


def test_side_sheet_and_identifiers(report, tmp_path):
    """A second sheet reads the same resolved side records as the artwork."""
    from jarvisplot.report.boxes import measure_ink, overlaps
    from jarvisplot.report.ops import CircleOp, LineOp, TextOp

    sheet = report.with_name("axes.json")
    plan = prepare(sheet)
    artwork, tagged = [b.measured.operations for b in plan.blocks if b.type == "figure"]
    assert not any(op.role == "cid" for op in artwork)
    ink, _, error = measure_ink(tagged, plan.fonts)
    assert error is None
    ids = [p for p in ink if p.role == "cid"]
    assert {p.operation.text for p in ids} == {
        f"{panel}.{side}"
        for panel in ("AX01", "RA01")
        for side in ("top", "bottom", "left", "right")
    }
    for tag in ids:
        for p in ink:
            if p is tag or not p.visible:
                continue
            if isinstance(p.operation, (CircleOp, TextOp)) or (
                isinstance(p.operation, LineOp)
                and (
                    p.role in ("major_tick", "minor_tick")
                    or p.data
                    and abs(p.operation.x1 - p.operation.x0) < 5
                )
            ):
                assert not overlaps(tag.raw, p.visible)
    build_report(sheet, tmp_path / "sides", both=True)
    md = (tmp_path / "sides" / "report.md").read_text()
    assert "RA01.right | Y | solid / 0.5 | inout / 4 | off | off" in md
    with fitz.open(tmp_path / "sides" / "JarvisPLOT-Flow-Print.pdf") as doc:
        assert len(doc) == 1
        assert len(doc[0].search_for("AX01.top")) == 2


def test_independent_sides_and_shared_scale(report):
    from jarvisplot.report.boxes import measure_ink

    def customize(card):
        sides = card["components"]["AX01"]["sides"]
        sides["top"]["frame"].update(visible=False)
        sides["top"]["major"].update(
            direction="out",
            positions=[110, 130],
            length=3,
            stroke=0.75,
            color="#3580BB",
        )
        sides["top"]["minor"].update(direction="inout", positions=[115, 125], length=2)
        sides["bottom"]["frame"].update(stroke=1.2, color="#1369BD", dash=[2, 1])
        sides["right"]["major"].update(visible=False, positions=[60, 120])
        sides["right"]["minor"].update(visible=False)
        sides["right"]["labels"].update(visible=True, size=6, text=["A", "B"])
        card["components"]["RA01"]["sides"]["left"]["labels"].update(visible=False)

    _edit_card(report, customize)
    plan = prepare(report)
    artwork = next(b.measured.operations for b in plan.blocks if b.type == "figure")
    ink, _, error = measure_ink(artwork, plan.fonts)
    assert error is None

    def ops(path):
        return [
            p.operation
            for p in ink
            if getattr(p.operation, "card_pointer", None) == "/components/" + path
        ]

    assert not ops("AX01/sides/top/frame")
    assert len(ops("RA01/sides/top/frame")) == 1
    (frame,) = ops("AX01/sides/bottom/frame")
    assert (frame.stroke, frame.dash, frame.color) == (1.2, (2, 1), "#1369BD")
    top = ops("AX01/sides/top/major")
    assert [(p.x0, p.y0, p.y1) for p in top] == [(70, 20, 17), (140, 20, 17)]
    assert all(t.color == "#3580BB" and t.stroke == 0.75 for t in top)
    assert [(p.y0, p.y1) for p in ops("AX01/sides/top/minor")] == [(21, 19)] * 2
    assert [p.x0 for p in ops("AX01/sides/bottom/major")] == [
        35,
        70,
        105,
        140,
        175,
        210,
        245,
    ]
    assert [p.x0 for p in ops("RA01/sides/bottom/major")] == [
        35,
        70,
        105,
        140,
        175,
        210,
        245,
    ]
    assert not ops("AX01/sides/right/major")
    assert [p.text for p in ops("AX01/sides/right/labels")] == ["A", "B"]
    assert not ops("RA01/sides/left/labels")
    assert [(t.x0, t.x1) for t in ops("RA01/sides/right/major")] == [(243, 247)] * 3
    assert [(t.x0, t.x1) for t in ops("RA01/sides/left/major")] == [(35, 31)] * 3
    assert all(p.y0 == 170 and p.y1 == 174 for p in ops("RA01/sides/bottom/major"))


@pytest.mark.parametrize(
    "side,part,changes,code",
    [
        ("top", "major", dict(direction="sideways"), "REPORT_INVALID_FIELD"),
        ("top", "frame", dict(stroke=0), "REPORT_INVALID_FIELD"),
        ("top", "minor", dict(positions=[102, 102]), "REPORT_SCHEMA"),
        ("top", "major", dict(positions=[161]), "REPORT_FIGURE_LAYOUT"),
        ("top", "major", dict(positions=[102]), "REPORT_FIGURE_LAYOUT"),
        ("left", "labels", dict(text=["one"]), "REPORT_FIGURE_LAYOUT"),
        ("left", "major", dict(length=6), "REPORT_FIGURE_LAYOUT"),
        ("right", "major", dict(length=15), "REPORT_FIGURE_LAYOUT"),
        ("bottom", "major", dict(direction="out"), "REPORT_FIGURE_LAYOUT"),
        ("bottom", "labels", dict(visible=True), "REPORT_FIGURE_LAYOUT"),
    ],
)
def test_bad_side_configuration(report, side, part, changes, code):
    _edit_card(
        report,
        lambda card: card["components"]["AX01"]["sides"][side][part].update(changes),
    )
    with pytest.raises(ReportFailure) as failure:
        prepare(report)
    d = failure.value.diagnostics[0]
    assert d.code == code
    assert d.pointer.startswith(f"/components/AX01/sides/{side}")


def test_facing_sides_share_the_gutter(report):
    def customize(card):
        for cid, side, length in (("AX01", "bottom", 2), ("RA01", "top", 1)):
            card["components"][cid]["sides"][side]["major"].update(
                direction="out", length=length
            )

    _edit_card(report, customize)
    prepare(report)
    _edit_card(
        report,
        lambda card: card["components"]["RA01"]["sides"]["top"]["major"].update(
            length=2
        ),
    )
    with pytest.raises(ReportFailure, match="4 pt in a 3 pt gutter"):
        prepare(report)
