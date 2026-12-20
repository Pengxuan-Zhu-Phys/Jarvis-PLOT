"""Deterministic developer tests. The benchmark tools stay outside distributions."""
from copy import deepcopy

import pytest

import benchmark_fonts as bench
from compare_plot_release import compare


def payload(counts=(1, 10), profile="quick"):
    detail = {f"rect-{count}": bench._summarize([100, 120], {}, cold=False, operations=count,
                                               formats=["pdf", "png"], dpi=96)
              for count in counts}
    return {"metadata": {"schema_version": 2, "parameters": {"mode": profile}},
            "scenarios": [bench._scenario("B05", "Batch", {}, detail=detail)]}


def test_measured_throughput_counts_operations_and_uses_real_median():
    metrics = bench._summarize([200, 100], {}, cold=False, operations=30)
    assert metrics["repeats"] == 2
    assert metrics["median_ms"] == 150
    assert metrics["time_per_operation_ms"] == 5
    assert metrics["operations_per_second"] == 200
    assert metrics["samples_ms"] == [200, 100]
    assert metrics["min_ms"] == 100 and metrics["p95_ms"] == metrics["max_ms"] == 200
    calls = []
    samples, _ = bench._time_call(lambda: calls.append(True), 3)
    assert len(samples) == 3 and len(calls) == 4


def test_functional_scenarios_have_no_fake_timings():
    metrics = bench._summarize([], {}, cold=None)
    assert metrics["measurement_type"] == "functional"
    assert metrics["median_ms"] is metrics["time_per_operation_ms"] is metrics["operations_per_second"] is None
    data = payload()
    data["scenarios"] = [bench._scenario("B08", "Cache", metrics)]
    assert bench._compare(data, data)[0]["status"] == "NOT_COMPARABLE"


def test_compare_rejects_different_workloads_without_speedups():
    for left, right in [(payload((100,), "full"), payload((1,))), (payload((100,)), payload((1,)))]:
        row, = bench._compare(left, right)
        assert row["status"] == "INCOMPATIBLE"
        assert "change_ms" not in row


@pytest.mark.parametrize("field,value", [("cold", True), ("operation_count", 100),
                                        ("workload", {"dpi": 216}), ("workload", {"formats": ["pdf"]})])
def test_compare_keeps_each_measurement_independent(field, value):
    left = payload()
    right = deepcopy(left)
    right["scenarios"][0]["detail"]["rect-1"][field] = value
    first, second = bench._compare(left, right)
    assert first["status"] == "INCOMPATIBLE" and "change_ms" not in first
    assert second["status"] == "COMPARABLE" and second["change_ms"] == 0


def test_functional_failure_propagates_to_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(bench, "_warm_matplotlib_index", lambda: None)
    monkeypatch.setattr(bench, "_write_ttc", lambda path: None)
    monkeypatch.setattr(bench, "_metadata", lambda params: {})
    for key in ("MPLBACKEND", "MPLCONFIGDIR", "JARVIS_HOME"):
        monkeypatch.setenv(key, "test")
    for n in range(1, 11):
        monkeypatch.setattr(bench, f"_b{n:02}", lambda *args: bench._scenario("B05", "Example", {}))
    broken = bench._scenario("B06", "Report", {}, detail={"preflight_ok": True, "pages": {"print": 8, "design": 9}})
    monkeypatch.setattr(bench, "_b06", lambda *args: broken)
    assert bench.main(["--quick", "--json"]) == 1
    import json
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert broken["status"] == "error"


def test_release_gate_requires_repeated_agreement():
    assert compare({"release": [100] * 6, "candidate": [80] * 6})["status"] == "PASS"
    assert compare({"release": [100] * 6, "candidate": [110] * 6})["status"] == "FAIL"
    assert compare({"release": [100] * 2, "candidate": [90] * 2})["status"] == "INCONCLUSIVE"
    assert compare({"release": [100] * 6, "candidate": [92, 110] * 3})["status"] == "INCONCLUSIVE"


def test_render_checks_fresh_files_and_signatures(monkeypatch, tmp_path):
    out = tmp_path / "plots"
    out.mkdir()
    (out / "rect.pdf").write_bytes(b"%PDF-")
    monkeypatch.setattr(bench, "_render_yaml", lambda path: None)
    with pytest.raises(ValueError, match="No plot"):
        bench._render_checked(tmp_path / "input.yaml", ["rect"])
    monkeypatch.setattr(bench, "_render_yaml", lambda path: (out / "rect.pdf").write_bytes(b"invalid"))
    with pytest.raises(ValueError, match="Invalid plot format"):
        bench._render_checked(tmp_path / "input.yaml", ["rect"])


def test_resource_and_hash_limits_fail_the_scenario():
    for entries, hashes, descriptors in [(513, 0, 12), (0, 1, 12), (0, 0, 20)]:
        metrics = {"cache_entries": {"metadata": entries}, "sha256_count": hashes}
        detail = {"extracted_entries": 0, "open_fds_before": 12, "open_fds_after": descriptors}
        case = bench._scenario("B09", "Growth", metrics, detail=detail)
        bench._validate(case)
        assert case["status"] == "error"


def test_release_gate_requires_both_baselines_and_timed_visuals():
    from compare_plot_release import assess, order_for_round

    keys = ["release", "release221"]
    orders = [order_for_round(keys, i) for i in range(6)]
    assert len(set(orders)) == 6
    assert all(sum(row[0] == k for row in orders) == 2 for k in [*keys, "candidate"])
    samples = {"release": [120] * 6, "release221": [95] * 6, "candidate": [100] * 6}
    warm = {k: {"proof": "same"} for k in samples}
    result = assess(samples, warm, True, keys)
    assert result["comparisons"]["v2.2.0"]["status"] == "PASS"
    assert result["comparisons"]["v2.2.1"]["status"] == result["status"] == "FAIL"
    samples["candidate"] = [90] * 6
    assert assess(samples, warm, True, keys)["status"] == "PASS"
    assert assess(samples, warm, False, keys)["status"] == "FAIL"
    warm["release221"]["proof"] = "different"
    assert assess(samples, warm, True, keys)["status"] == "FAIL"


def test_report_workers_never_share_yaml_caches(tmp_path, monkeypatch):
    import compare_plot_release as gate

    source = tmp_path / "Example" / "publication"
    source.mkdir(parents=True)
    for name in ("standard.yaml", "components.json", "font-alignment.json"):
        (source / name).write_text(name)
    (source / ".cache").mkdir()
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    task = gate.workload("report", "pdf", 96, {})
    for worker in ("release", "release221", "candidate"):
        folder = tmp_path / worker
        folder.mkdir()
        card = gate.prepare_input(folder, task)
        assert card == folder / "components.json"
        assert (card.parent / "standard.yaml").read_text() == "standard.yaml"
        assert (card.parent / "font-alignment.json").exists()
        (card.parent / ".cache").mkdir()
        assert gate.prepare_input(folder, task) == card
    (source / "standard.yaml").write_text("changed")
    assert gate.workload("report", "pdf", 96, {})["input_sha256"] != task["input_sha256"]
