#!/usr/bin/env python3
"""Developer benchmark for the Jarvis-PLOT font system.

This is not a public ``jplot`` command. It writes only to a temporary
directory or to ``--out``. It does not install fonts into the operating
system, and it does not read or write the user's Jarvis home.
"""

from __future__ import annotations

import argparse
import json
import math
from statistics import median
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ns(start: int, end: int) -> float:
    return (end - start) / 1_000_000


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if fraction == 0.5:
        return median(ordered)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _git() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(args, cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    revision = run("git", "rev-parse", "--short", "HEAD")
    dirty = bool(run("git", "status", "--porcelain"))
    return {"revision": revision or None, "dirty": dirty}


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def _metadata(parameters: dict) -> dict:
    from jarvisplot.version import get_version

    return {
        "benchmark": "jarvisplot-fonts",
        "schema_version": 2,
        "jarvisplot": get_version(),
        "git": _git(),
        "python": platform.python_version(),
        "matplotlib": _package_version("matplotlib"),
        "fonttools": _package_version("fonttools"),
        "reportlab": _package_version("reportlab"),
        "system": platform.system(),
        "machine": platform.machine(),
        "parameters": parameters,
    }


def _stats() -> dict:
    from jarvisplot.fontsys.stats import snapshot

    return snapshot()


def _reset_counts() -> None:
    from jarvisplot.fontsys.stats import reset_stats

    reset_stats()


def _cold_caches() -> None:
    from jarvisplot.fontsys import faces
    from jarvisplot.fontsys.resolver import clear_resolution_cache

    from jarvisplot.fontsys.adapters import clear_compatibility_cache

    clear_compatibility_cache()
    faces._SHA.clear()
    faces._META.clear()
    faces._CMAP.clear()
    faces._EXTRACTED.clear()
    clear_resolution_cache()
    _reset_counts()


def _summarize(samples: list[float], counts: dict, *, cold: bool | None, operations: int = 1, **workload) -> dict:
    if operations <= 0 or any(not math.isfinite(value) or value < 0 for value in samples):
        raise ValueError("Expected positive operations and finite nonnegative timings")
    elapsed = samples[-1] if samples else None
    midpoint = median(samples) if samples else None
    return {
        "measurement_type": "timed" if samples else "functional",
        "samples_ms": samples,
        "repeats": len(samples),
        "operation_count": operations if samples else None,
        "workload": workload,
        "cold": cold,
        "elapsed_ms": elapsed,
        "median_ms": _percentile(samples, 0.5),
        "min_ms": min(samples) if samples else None,
        "max_ms": max(samples) if samples else None,
        "p95_ms": _percentile(samples, 0.95),
        "operations_per_second": operations * 1000 / midpoint if midpoint else None,
        "time_per_operation_ms": midpoint / operations if samples else None,
        **{key: counts.get(key) for key in (
            "font_resolution_count", "sha256_count", "bytes_hashed", "metadata_parse_count",
            "collection_extraction_count", "registry_read_count", "compatibility_probe_count",
            "cache_hits", "cache_misses", "cache_entries",
        )},
        "peak_memory_bytes": counts.get("peak_memory_bytes"),
        "prefer": "lower",
    }


def _time_call(function, repeats: int, *, warmup: bool = True) -> tuple[list[float], dict]:
    if warmup:
        function()
    _reset_counts()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        samples.append(_ns(start, time.perf_counter_ns()))
    return samples, _stats()


def _scenario(identifier: str, name: str, metrics: dict, *, detail: dict | None = None, status: str = "ok") -> dict:
    return {
        "id": identifier,
        "name": name,
        "status": status,
        "metrics": metrics,
        "detail": detail or {},
    }


def _available(family: str) -> bool:
    from jarvisplot.fonts import resolve_font

    try:
        found = resolve_font(family)
    except (OSError, ValueError):
        return False
    return bool(found.get("ok")) and bool(found.get("file"))


def _warm_matplotlib_index() -> None:
    """Write Matplotlib's font list into the current ``MPLCONFIGDIR``.

    Cold-process timings then measure Jarvis cache misses, not a first-time
    scan of every system font. The child process still starts with empty
    Jarvis caches.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    from matplotlib import font_manager

    font_manager.fontManager.ttflist


def _b01(work: Path) -> dict:
    """Cold resolution in a fresh process."""
    script = work / "cold_resolve.py"
    script.write_text(
        "import json, os, time\n"
        f"os.environ['JARVIS_HOME'] = {str(work / 'home')!r}\n"
        f"os.environ['MPLCONFIGDIR'] = {str(work / 'mpl')!r}\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "start = time.perf_counter_ns()\n"
        "from jarvisplot.fonts import resolve_font\n"
        "from jarvisplot.fontsys.stats import snapshot\n"
        "initialized = time.perf_counter_ns()\n"
        "requests = ['@sans', '@serif', '@mono', '@body', '@math', 'DejaVu Sans', 'DejaVuSans.ttf']\n"
        "rows = []\n"
        "for request in requests:\n"
        "    before = time.perf_counter_ns()\n"
        "    try:\n"
        "        found = resolve_font(request)\n"
        "        status = found.get('status')\n"
        "        family = found.get('family')\n"
        "    except Exception as exc:\n"
        "        status, family = type(exc).__name__, None\n"
        "    rows.append({'request': request, 'status': status, 'family': family,\n"
        "                 'elapsed_ms': (time.perf_counter_ns() - before) / 1_000_000})\n"
        "print(json.dumps({'init_ms': (initialized - start) / 1_000_000, 'rows': rows, 'counts': snapshot()}))\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        return _scenario("B01", "Cold resolution", {}, status="error", detail={"message": completed.stderr[-2000:]})
    payload = json.loads(completed.stdout)
    samples = [row["elapsed_ms"] for row in payload["rows"]]
    metrics = _summarize([sum(samples)], payload["counts"], cold=True, operations=len(samples),
                         requests=[row["request"] for row in payload["rows"]])
    return _scenario("B01", "Cold resolution", metrics, detail={
        "init_ms": payload["init_ms"],
        "requests": [
            {"request": row["request"], "status": row["status"], "family": row["family"], "elapsed_ms": row["elapsed_ms"]}
            for row in payload["rows"]
        ],
    })


def _b02(repeats: int, full: bool) -> dict:
    from jarvisplot.fonts import resolve_font

    counts = [100, 1000] + ([10_000] if full else [])
    detail = {}
    last_metrics = {}
    _cold_caches()
    resolve_font("@sans")
    for count in counts:
        def once(count=count):
            for _ in range(count):
                resolve_font("@sans")

        samples, counts_payload = _time_call(once, repeats, warmup=False)
        metrics = _summarize(samples, counts_payload, cold=False, operations=count, family="@sans")
        detail[str(count)] = metrics
        last_metrics = metrics
    return _scenario("B02", "Warm resolution", last_metrics, detail=detail)


def _pin(family: str, count: int) -> None:
    from matplotlib import pyplot as plt
    from jarvisplot.font_runtime import pin_figure_fonts

    figure = plt.figure()
    axis = figure.add_subplot(111)
    for _ in range(count):
        axis.text(0.2, 0.2, "Sample", fontfamily=family)
    pin_figure_fonts(figure)
    plt.close(figure)


def _b03(full: bool, synthetic: Path | None) -> dict:
    counts = [10, 50, 100] + ([500, 1000] if full else [])
    families = ["DejaVu Sans"]
    if _available("Fira Code"):
        families.append("Fira Code")
    if _available("Helvetica"):
        families.append("Helvetica")
    if synthetic is not None:
        families.append(str(synthetic))
    detail = {}
    last = {}
    for family in families:
        label = Path(family).name if family.endswith(".ttc") else family
        detail[label] = {}
        for count in counts:
            _cold_caches()
            start = time.perf_counter_ns()
            _pin(family, count)
            elapsed = _ns(start, time.perf_counter_ns())
            metrics = _summarize([elapsed], _stats(), cold=True, operations=count,
                                 family=label, artist_count=count)
            detail[label][str(count)] = metrics
            last = metrics
    return _scenario("B03", "Identical text artists", last, detail=detail)


def _b04() -> dict:
    from matplotlib import pyplot as plt
    from jarvisplot.font_runtime import pin_figure_fonts

    def build(size: float):
        figure = plt.figure()
        axis = figure.add_subplot(111)
        axis.set_xlabel("Time", fontfamily="DejaVu Sans", fontsize=size)
        axis.set_ylabel("Amplitude", fontfamily="DejaVu Serif", fontsize=size)
        axis.tick_params(labelsize=size)
        axis.plot([0, 1], [0, 1], label="model")
        axis.legend(prop={"family": "DejaVu Sans", "size": size})
        axis.set_title(r"$E = mc^{2}$", fontsize=size)
        axis.text(0.2, 0.6, "Rotated", rotation=30, fontfamily="DejaVu Sans", fontsize=size, fontweight="bold")
        axis.text(0.2, 0.3, "Jarvis-PLOT", fontfamily="DejaVu Sans", fontsize=size - 1)
        return figure

    _cold_caches()
    figure = build(10)
    pin_figure_fonts(figure)
    plt.close(figure)
    before = _stats()["sha256_count"]
    _reset_counts()
    start = time.perf_counter_ns()
    figure = build(14)
    pin_figure_fonts(figure)
    elapsed = _ns(start, time.perf_counter_ns())
    plt.close(figure)
    metrics = _summarize([elapsed], _stats(), cold=False)
    metrics["sha256_count_before_size_change"] = before
    return _scenario("B04", "Mixed typography", metrics, detail={
        "note": "The second pin changes font size only. New hashes mean a size change re-read a file.",
    })


def _render_yaml(path: Path) -> None:
    from jarvisplot.core import JarvisPLOT

    JarvisPLOT(argv=[str(path)]).init()


def _write_rect(path: Path, dpi: int) -> None:
    path.write_text(
        "version: '0.3'\n"
        "DataSet:\n"
        "  - name: scan\n"
        "    type: generated\n"
        "    generate:\n"
        "      columns:\n"
        "        x: {linspace: [0.0, 10.0, 41]}\n"
        "        y: {expr: \"exp(-0.12*x)*(1.2 + sin(2*x))\"}\n"
        "Figures:\n"
        "  - name: rect\n"
        "    style: [publication_2x1, rect]\n"
        "    frame:\n"
        "      ax:\n"
        "        title: Decaying oscillation\n"
        "        xlim: [0, 10]\n"
        "        ylim: [0, 2.7]\n"
        "        labels: {x: Time (s), y: Amplitude}\n"
        "    layers:\n"
        "      - name: curve\n"
        "        axes: ax\n"
        "        method: plot\n"
        "        data: [{source: scan}]\n"
        "        coordinates: {x: {expr: x}, y: {expr: y}}\n"
        f"output: {{dir: ./plots, formats: [pdf, png], dpi: {dpi}}}\n",
        encoding="utf-8",
    )


def _render_checked(path: Path, names: list[str]) -> None:
    outputs = [path.parent / "plots" / f"{name}.{fmt}" for name in names for fmt in ("pdf", "png")]
    for output in outputs:
        output.unlink(missing_ok=True)
    _render_yaml(path)
    for output in outputs:
        if not output.is_file():
            raise ValueError(f"No plot was written to {output}")
        signature = b"%PDF-" if output.suffix == ".pdf" else b"\x89PNG\r\n\x1a\n"
        with output.open("rb") as stream:
            if stream.read(len(signature)) != signature:
                raise ValueError(f"Invalid plot format in {output}")


def _b05(work: Path, full: bool, repeats: int) -> dict:
    import yaml
    source = ROOT / "Example" / "publication" / "standard.yaml"
    copied = work / "standard.yaml"
    text = source.read_text(encoding="utf-8").replace("dpi: 216", "dpi: 96")
    copied.write_text(text, encoding="utf-8")
    names = [f["name"] for f in yaml.safe_load(text)["Figures"]]
    samples, counters = _time_call(lambda: _render_checked(copied, names), repeats)
    styles = _summarize(samples, counters, cold=False, operations=len(names),
                        styles=names, formats=["pdf", "png"], dpi=96)
    rect = work / "rect.yaml"
    _write_rect(rect, 96)
    batches = [1] + ([10, 100] if full else [])
    detail = {"styles": styles}
    last = styles
    for count in batches:
        def once(count=count):
            for _ in range(count):
                _render_checked(rect, ["rect"])

        samples, payload = _time_call(once, repeats, warmup=count == 1)
        metrics = _summarize(samples, payload, cold=False, operations=count, styles=["rect"],
                             formats=["pdf", "png"], dpi=96)
        detail[f"rect_x{count}"] = metrics
        last = metrics
    return _scenario("B05", "Batch figures", last, detail=detail)


def _pdf_pages(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def publication_inputs(root: Path) -> dict[str, str]:
    """Snapshot only the public report and its live sources, excluding caches."""
    return {name: (root / "Example" / "publication" / name).read_text(encoding="utf-8")
            for name in ("components.json", "standard.yaml", "font-alignment.json")}


def _b06(work: Path, repeats: int) -> dict:
    from jarvisplot.fonts import FontManager
    from jarvisplot.report.api import build_report

    source = work / "report-input"
    source.mkdir()
    for name, content in publication_inputs(ROOT).items():
        (source / name).write_text(content, encoding="utf-8")
    document = source / "components.json"
    detail = {}
    _reset_counts()
    start = time.perf_counter_ns()
    checked = FontManager().check(document=document)
    detail["preflight"] = _summarize([_ns(start, time.perf_counter_ns())], _stats(), cold=False)
    detail["preflight_ok"] = checked.get("ok")
    out = work / "report"
    out.mkdir(parents=True, exist_ok=True)
    _reset_counts()
    start = time.perf_counter_ns()
    built = build_report(document, out, both=True)
    metrics = _summarize([_ns(start, time.perf_counter_ns())], _stats(), cold=True)
    print_pdf = out / "JarvisPLOT-Flow-Print.pdf"
    design_pdf = out / "JarvisPLOT-Flow-Design.pdf"
    detail["pages"] = {"print": _pdf_pages(print_pdf), "design": _pdf_pages(design_pdf), "plans": built.get("pages")}
    def warm():
        target = work / "report-warm"
        files = [target / p.name for p in (print_pdf, design_pdf)]
        for path in files:
            path.unlink(missing_ok=True)
        build_report(document, target, both=True)
        if any(_pdf_pages(path) != 9 for path in files):
            raise ValueError("Warm report must have nine pages in each PDF")

    samples, counters = _time_call(warm, repeats, warmup=False)
    detail["warm_build"] = _summarize(samples, counters, cold=False)
    return _scenario("B06", "Report generation", metrics, detail=detail)


def _b07(repeats: int) -> dict:
    from jarvisplot.fonts import font_inventory

    calls = {
        "aliases": lambda: font_inventory(),
        "faces": lambda: font_inventory(all_faces=True),
        "managed": lambda: font_inventory(source="managed"),
        "filtered": lambda: font_inventory(query="DejaVu"),
        "refresh": lambda: font_inventory(refresh=True, query="DejaVu"),
    }
    detail = {}
    last = {}
    for name, function in calls.items():
        sizes = []
        samples, counters = _time_call(lambda: sizes.append(function().get("count")), repeats,
                                       warmup=name != "refresh")
        metrics = _summarize(samples, counters, cold=name == "refresh")
        metrics["rows"] = sizes[-1]
        detail[name] = metrics
        last = metrics
    return _scenario("B07", "Font inventory", last, detail=detail)


def _b08(work: Path) -> dict:
    from jarvisplot.fonts import resolve_font, reset_font_card, update_font_card
    from jarvisplot.fontsys.faces import content_id
    from jarvisplot.fontsys.installer import install_file, remove_face
    from jarvisplot.fontsys.registry import read_registry, registry_path, FontDataError

    dejavu = resolve_font("DejaVu Sans")["file"]
    content_id(Path(dejavu))
    resolve_font("DejaVu Sans Mono")
    _reset_counts()
    update_font_card("families.mono", "DejaVu Sans Mono")
    mono = resolve_font("@mono")
    reset_font_card("families.mono")
    content_id(Path(dejavu))
    after_alias = _stats()["sha256_count"]
    face = _write_face(work / "managed.ttf", family="Jarvis Bench Face", weight=400, ps_name="JarvisBench-Regular")
    installed = install_file(face)
    resolved = resolve_font("Jarvis Bench Face")
    face_id = installed["installed"][0]
    remove_face(face_id, yes=True)
    try:
        gone = resolve_font("Jarvis Bench Face")
    except (OSError, ValueError) as exc:
        gone = {"status": "MISSING", "reason": str(exc)}
    other_home = work / "other-home"
    other_home.mkdir()
    os.environ["JARVIS_HOME"] = str(other_home)
    try:
        switched = resolve_font("DejaVu Sans")
        path = registry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"schema_version":1,"faces":[null]}')
        try:
            read_registry()
        except FontDataError:
            pass
        else:
            raise ValueError("Malformed registry passed validation")
    finally:
        os.environ["JARVIS_HOME"] = str(work / "home")
    target = work / "replaced.ttf"
    _write_face(target, family="Jarvis Replaced", weight=400, ps_name="JarvisReplaced-Regular")
    first = resolve_font(str(target), 400, strict=True)
    time.sleep(0.01)
    _write_face(target, family="Jarvis Replaced", weight=700, ps_name="JarvisReplaced-Bold")
    second = resolve_font(str(target), 400, strict=True)
    target.unlink()
    try:
        deleted = not resolve_font(str(target), 400, strict=True)["ok"]
    except (ValueError, OSError):
        deleted = True
    return _scenario("B08", "Cache invalidation", _summarize([], _stats(), cold=None), detail={
        "mono_family": mono.get("family"),
        "mono_status": mono.get("status"),
        "unrelated_hashes_after_alias_change": after_alias,
        "installed_status": resolved.get("status"),
        "removed_status": gone.get("status"),
        "switched_home_status": switched.get("status"),
        "replaced_file_changed": (first["ok"] and first["sha256"] != second["sha256"]
                                  and not second["ok"] and second["actual_weight"] == 700),
        "deleted_file_rejected": deleted,
    })


def _b09(full: bool) -> dict:
    import resource

    iterations = 40 if full else 8
    _pin("DejaVu Sans", 20)
    _reset_counts()
    tracemalloc.start()
    start_fds = _open_fds()
    start = time.perf_counter_ns()
    for _ in range(iterations):
        _pin("DejaVu Sans", 20)
    elapsed = _ns(start, time.perf_counter_ns())
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    metrics = _summarize([elapsed], _stats(), cold=False, operations=iterations, artist_count=20)
    metrics["peak_memory_bytes"] = max(peak, rss)
    from jarvisplot.fontsys import faces
    return _scenario("B09", "Long-running process", metrics, detail={
        "iterations": iterations,
        "open_fds_before": start_fds,
        "open_fds_after": _open_fds(),
        "extracted_entries": len(faces._EXTRACTED),
        "traced_peak_bytes": peak,
    })


def _open_fds() -> int | None:
    dev = Path("/dev/fd")
    try:
        return len(list(dev.iterdir()))
    except OSError:
        return None


def _b10(work: Path) -> dict:
    from jarvisplot.fonts import resolve_font
    from jarvisplot.fontsys.installer import install_file

    _reset_counts()
    face = _write_face(work / "standard.ttf", family="Jarvis Managed Standard", weight=400, ps_name="JarvisManagedStandard-Regular")
    install_file(face)
    managed = resolve_font("Jarvis Managed Standard")
    bundled = resolve_font("DejaVu Sans")
    observed = {}
    from jarvisplot.fontsys.decision import evaluate_resolution
    if not evaluate_resolution(managed, renderer="figure").accepted:
        raise ValueError("Managed face is not usable by the figure renderer")
    if evaluate_resolution({**managed, "status": "FALLBACK"}, strict=True).accepted:
        raise ValueError("Strict mode accepted a fallback")
    if evaluate_resolution(managed, renderer="missing-benchmark-adapter").accepted:
        raise ValueError("An unregistered renderer passed validation")
    for alias in ("@sans", "@mono"):
        found = resolve_font(alias)
        observed[alias] = {"status": found.get("status"), "family": found.get("family")}
    return _scenario("B10", "Managed and bundled fonts", _summarize([], _stats(), cold=None), detail={
        "managed_status": managed.get("status"),
        "bundled_status": bundled.get("status"),
        "aliases": observed,
        "note": "System font directories stay in place. This scenario checks a managed face and the bundled DejaVu face.",
    })


def _write_face(path: Path, *, family: str, weight: int, ps_name: str) -> Path:
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    path.parent.mkdir(parents=True, exist_ok=True)
    glyphs = [chr(code) for code in range(32, 127) if chr(code) != " "]
    order = [".notdef", "space", *glyphs]
    cmap = {32: "space"}
    for char in glyphs:
        cmap[ord(char)] = char
    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder(order)
    builder.setupCharacterMap(cmap)
    glyf = {}
    metrics = {}
    for name in order:
        pen = TTGlyphPen(None)
        width = 300 if name in {".notdef", "space"} else 600
        if name not in {".notdef", "space"}:
            pen.moveTo((40, 0))
            pen.lineTo((width - 40, 0))
            pen.lineTo((width - 40, 680))
            pen.lineTo((40, 680))
            pen.closePath()
        glyf[name] = pen.glyph()
        metrics[name] = (width, 0)
    builder.setupGlyf(glyf)
    builder.setupHorizontalMetrics(metrics)
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({
        "familyName": family, "styleName": "Regular", "typographicFamily": family,
        "typographicSubfamily": "Regular", "uniqueFontIdentifier": ps_name,
        "fullName": family, "psName": ps_name, "version": "Version 1.000",
    })
    builder.setupOS2(
        sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200,
        usWeightClass=weight, fsSelection=64 if weight < 700 else 32,
        sCapHeight=700, sxHeight=500, achVendID="JPLT",
    )
    builder.setupPost()
    builder.setupHead()
    builder.font["head"].macStyle = 1 if weight >= 700 else 0
    builder.save(path)
    return path


def _write_ttc(path: Path) -> Path:
    from fontTools.ttLib import TTCollection, TTFont

    regular = _write_face(path.with_name("regular.ttf"), family="Jarvis Bench Collection", weight=400, ps_name="JarvisBenchCollection-Regular")
    bold = _write_face(path.with_name("bold.ttf"), family="Jarvis Bench Collection", weight=700, ps_name="JarvisBenchCollection-Bold")
    collection = TTCollection()
    collection.fonts = [TTFont(str(regular)), TTFont(str(bold))]
    collection.save(str(path))
    return path


def _compatible(baseline: dict, current: dict) -> list[str]:
    warnings = []
    for key in ("benchmark", "schema_version", "python", "matplotlib", "fonttools", "reportlab", "system", "machine"):
        if baseline.get(key) != current.get(key):
            warnings.append(f"{key} differs ({baseline.get(key)} -> {current.get(key)})")
    if baseline.get("parameters", {}).get("mode") != current.get("parameters", {}).get("mode"):
        warnings.append("Quick and full profiles have different workloads")
    return warnings


def _measurements(item):
    """Yield individual measurements. A batch summary is never a workload."""
    detail = item.get("detail", {})
    if item["id"] == "B03":
        for family, batches in detail.items():
            for count, metrics in batches.items():
                yield f"{family}/{count}", metrics
    elif item["id"] in {"B02", "B05", "B07"}:
        yield from detail.items()
    else:
        yield "main", item.get("metrics", {})
        if item["id"] == "B06":
            for name in ("preflight", "warm_build"):
                if name in detail:
                    yield name, detail[name]


def _rows(payload):
    for item in payload["scenarios"]:
        for part, metrics in _measurements(item):
            label = item["name"] if part == "main" else f'{item["name"]} / {part}'
            yield (item["id"], part), (label, metrics, item.get("status"))


def _compare(baseline: dict, current: dict) -> list[dict]:
    previous = dict(_rows(baseline))
    incompatible = _compatible(baseline["metadata"], current["metadata"])
    rows = []
    for key, (name, now, status) in _rows(current):
        row = {"id": key[0], "workload_id": key[1], "name": name}
        rows.append(row)
        _, old, old_status = previous.get(key, (None, {}, None))
        if incompatible or any(old.get(k) != now.get(k) for k in ("cold", "workload", "operation_count")):
            row["status"] = "INCOMPATIBLE"
        elif (status != "ok" or old_status != "ok" or old.get("median_ms") is None
              or now.get("median_ms") is None):
            row["status"] = "NOT_COMPARABLE"
        else:
            row.update(status="COMPARABLE", baseline_ms=old["median_ms"], current_ms=now["median_ms"],
                       change_ms=now["median_ms"] - old["median_ms"], prefer="lower")
    return rows


def _display_rows(payload: dict):
    return [(name, metrics) for _, (name, metrics, _) in _rows(payload)]


def _validate(item):
    """Turn functional failures into a failed scenario and nonzero process exit."""
    case, detail = item["id"], item.get("detail", {})
    if item["status"] != "ok":
        return
    if case == "B01":
        ok = all(r["status"] in {"EXACT", "FALLBACK"} for r in detail["requests"])
    elif case == "B03":
        ok = all(len({(m["sha256_count"], m["bytes_hashed"], m["metadata_parse_count"])
                      for m in batches.values()}) == 1 for batches in detail.values())
    elif case in {"B02", "B04"}:
        ok = all(m["sha256_count"] == 0 for _, m in _measurements(item))
    elif case == "B06":
        ok = detail["preflight_ok"] and detail["pages"]["print"] == detail["pages"]["design"] == 9
    elif case == "B08":
        ok = (detail["mono_family"] == "DejaVu Sans Mono" and detail["mono_status"] == "EXACT"
              and detail["installed_status"] == "EXACT" and detail["removed_status"] == "MISSING"
              and detail["switched_home_status"] == "EXACT" and detail["replaced_file_changed"]
              and detail["deleted_file_rejected"] and detail["unrelated_hashes_after_alias_change"] == 0)
    elif case == "B09":
        before, after = detail["open_fds_before"], detail["open_fds_after"]
        ok = (all(size <= 512 for size in item["metrics"]["cache_entries"].values())
              and detail["extracted_entries"] <= 512 and (before is None or after is None or after <= before + 2)
              and item["metrics"]["sha256_count"] == 0)
    elif case == "B10":
        ok = (detail["managed_status"] == detail["bundled_status"] == "EXACT"
              and all(r["status"] in {"EXACT", "FALLBACK"} for r in detail["aliases"].values()))
    else:
        ok = True
    if not ok:
        item["status"] = "error"
        item["error"] = f"{case} failed its functional checks. Inspect the recorded metrics and detail."


def _print_human(payload: dict, comparison: list[dict], warnings: list[str]) -> None:
    from rich import box
    from rich.console import Console
    from rich.table import Table

    console = Console(highlight=False)
    console.print("[bold]Jarvis-PLOT Font Benchmark[/bold]")
    meta = payload["metadata"]
    console.print(
        f"{meta['jarvisplot']}  {meta['git']['revision']}"
        f"{' dirty' if meta['git']['dirty'] else ''}  "
        f"Python {meta['python']}  Matplotlib {meta['matplotlib']}"
    )
    table = Table(box=box.SIMPLE, show_edge=False, padding=(0, 1))
    table.add_column("Scenario")
    table.add_column("Median ms", justify="right")
    table.add_column("Hashes", justify="right")
    table.add_column("Reads", justify="right")
    table.add_column("Cache hit", justify="right")
    for label, metrics in _display_rows(payload):
        hits = metrics.get("cache_hits")
        misses = metrics.get("cache_misses")
        ratio = None
        if isinstance(hits, int) and isinstance(misses, int) and hits + misses:
            ratio = f"{hits / (hits + misses):.0%}"
        table.add_row(
            label,
            "—" if metrics.get("median_ms") is None else f"{metrics['median_ms']:.2f}",
            "—" if metrics.get("sha256_count") is None else str(metrics["sha256_count"]),
            "—" if metrics.get("registry_read_count") is None else str(metrics["registry_read_count"]),
            ratio or "—",
        )
    console.print(table)
    for item in payload["scenarios"]:
        if item["status"] != "ok":
            console.print(f"[red]{item['id']} failed[/red]", item.get("error", item.get("detail")))
    if comparison:
        compared = Table(box=box.SIMPLE, show_edge=False, padding=(0, 1), title="Baseline comparison (lower time is better)")
        compared.add_column("Scenario")
        compared.add_column("Baseline", justify="right")
        compared.add_column("Current", justify="right")
        compared.add_column("Change", justify="right")
        for row in comparison:
            if row["status"] != "COMPARABLE":
                compared.add_row(row["name"], "—", "—", row["status"])
                continue
            compared.add_row(row["name"], f"{row['baseline_ms']:.2f}", f"{row['current_ms']:.2f}", f"{row['change_ms']:+.2f}")
        console.print(compared)
    for warning in warnings:
        console.print(f"[yellow]Environment differs: {warning}. Do not treat the timing delta as a regression by itself.[/yellow]")


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python tools/benchmark_fonts.py", description="Benchmark the Jarvis-PLOT font system.")
    parser.add_argument("--quick", action="store_true", help="smaller batches")
    parser.add_argument("--full", action="store_true", help="include the large batches")
    parser.add_argument("--repeat", type=int, default=None, help="timed repeats for warm measurements")
    parser.add_argument("--json", action="store_true", help="write JSON to stdout")
    parser.add_argument("--out", type=Path, help="write the JSON result to this path")
    parser.add_argument("--baseline", type=Path, help="earlier JSON result to compare")
    args = parser.parse_args(argv)
    if args.full and args.quick:
        parser.error("Choose one profile.")
    if args.repeat is not None and args.repeat < 1:
        parser.error("--repeat must be positive.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse(list(sys.argv[1:] if argv is None else argv))
    full = bool(args.full) and not args.quick
    repeats = args.repeat if args.repeat is not None else (5 if full else 3)
    parameters = {"mode": "full" if full else "quick", "repeat": repeats}
    with tempfile.TemporaryDirectory(prefix="jarvisplot-font-bench-") as temporary:
        work = Path(temporary)
        home = work / "home"
        mpl = work / "mpl"
        home.mkdir()
        mpl.mkdir()
        os.environ["JARVIS_HOME"] = str(home)
        os.environ["MPLCONFIGDIR"] = str(mpl)
        os.environ["MPLBACKEND"] = "Agg"
        _warm_matplotlib_index()
        scenarios = []
        calls = [
            (_b01, work), (_b02, repeats, full), (_b03, full, _write_ttc(work / "collection.ttc")),
            (_b04,), (_b05, work, full, repeats), (_b06, work, repeats), (_b07, repeats),
            (_b08, work), (_b09, full), (_b10, work),
        ]
        for i, (function, *params) in enumerate(calls, 1):
            try:
                item = function(*params)
                _validate(item)
            except (OSError, ValueError, RuntimeError, SystemExit) as exc:
                item = _scenario(f"B{i:02}", function.__name__, {}, status="error",
                                 detail={"message": f"{type(exc).__name__}: {exc}"})
            scenarios.append(item)
        passed = all(item["status"] == "ok" for item in scenarios)
        payload = {"metadata": _metadata(parameters), "scenarios": scenarios, "ok": passed}
        warnings = []
        comparison = []
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            warnings = _compatible(baseline.get("metadata") or {}, payload["metadata"])
            comparison = _compare(baseline, payload)
            payload["comparison"] = comparison
            payload["environment_warnings"] = warnings
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.json:
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            _print_human(payload, comparison, warnings)
            if args.out:
                print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
