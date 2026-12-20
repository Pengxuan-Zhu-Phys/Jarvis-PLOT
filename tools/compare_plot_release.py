#!/usr/bin/env python3
"""Compare trusted Jarvis-PLOT builds in alternating isolated interpreters."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "v2.2.0"
BASELINES = {"release": RELEASE, "release221": "v2.2.1"}
FORMATS = ("pdf", "png", "pdf+png")
CASES = ("rect1", "rect10", "rect100", "publication", "a4paper", "gambit", "report")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(root):
    package = root / "jarvisplot"
    return {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in sorted(package.rglob("*"))
            if p.is_file() and p.suffix in {".py", ".json", ".yaml", ".png"}}


def unpack(wheel, root, *, release=None):
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(root)
    if release:
        # A previous development wheel can have exactly the same version label.
        tree = subprocess.check_output(
            ["git", "ls-tree", "-r", release, "jarvisplot"], cwd=ROOT, text=True)
        expected = {line.split("\t")[1]: line.split()[2] for line in tree.splitlines()}
        actual = {}
        for p in (root / "jarvisplot").rglob("*"):
            if p.is_file():
                blob = p.read_bytes()
                actual[p.relative_to(root).as_posix()] = hashlib.sha1(
                    f"blob {len(blob)}\0".encode() + blob).hexdigest()
        if not actual or actual != expected:
            raise ValueError(f"Wheel contents do not match {release}")
    return root


def inputs(folder, dpi):
    import yaml
    from benchmark_fonts import _write_rect

    folder.mkdir()
    _write_rect(folder / "rect.yaml", dpi)
    rect = (folder / "rect.yaml").read_text()
    standard = (ROOT / "Example/publication/standard.yaml").read_text()
    data = yaml.safe_load(standard)
    cloud = next(fig for fig in data["Figures"] if fig["name"] == "rectcmap")
    cloud["style"] = ["gambit_2x1", "rectcmap"]
    data["Figures"] = [cloud]
    return {"rect": rect, "a4paper": rect.replace("publication_2x1", "a4paper_2x1"),
            "publication": standard, "gambit": yaml.safe_dump(data, sort_keys=False)}


def workload(case, fmt, dpi, cards):
    if case == "report":
        from benchmark_fonts import publication_inputs

        sources = publication_inputs(ROOT)
        return dict(id="report", count=1, formats=["pdf"], names=["JarvisPLOT-Flow-Print", "JarvisPLOT-Flow-Design"],
                    input_sha256=digest(json.dumps(sources, sort_keys=True).encode()), report=sources)
    import yaml

    card = cards["rect" if case.startswith("rect") else case]
    formats = fmt.split("+")
    # Keep the original rect YAML, including its expressions and output settings.
    if case == "gambit":
        cfg = yaml.safe_load(card)
        cfg["output"].update(formats=formats, dpi=dpi)
        card = yaml.safe_dump(cfg, sort_keys=False)
    else:
        card = card.replace("[pdf, png]", "[" + ", ".join(formats) + "]").replace("dpi: 216", f"dpi: {dpi}")
    cfg = yaml.safe_load(card)
    if cfg["output"]["formats"] != formats or cfg["output"]["dpi"] != dpi:
        raise ValueError("Output settings do not match the workload")
    count = int(case[4:]) if case.startswith("rect") else (1 if case == "publication" else 3)
    return dict(id=f"{case}-{fmt}", count=count, dpi=dpi, formats=formats, yaml=card,
                input_sha256=digest(card.encode()), names=[f["name"] for f in cfg["Figures"]])


def proof(paths, report):
    import fitz
    from PIL import Image

    result = {}
    for path in paths:
        if path.suffix == ".pdf":
            with fitz.open(path) as pdf:
                if len(pdf) != (9 if report else 1):
                    raise ValueError(f"Unexpected page count in {path}")
                result[path.name] = {dpi: [digest(page.get_pixmap(dpi=dpi).samples) for page in pdf]
                                     for dpi in (96, 216)}
        else:
            with Image.open(path) as png:
                result[path.name] = [png.size, digest(png.convert("RGBA").tobytes())]
    if report:
        layout = []
        for path in sorted((paths[0].parent / "pages").rglob("*layout.json")):
            layout.extend([[row[key] for key in ("cid", "x", "y", "w", "h")]
                           for row in json.loads(path.read_text())])
        if len(layout) != 1330:
            raise ValueError(f"Report layout has {len(layout)} records")
        result["layout"] = [len(layout), digest(json.dumps(layout).encode())]
    return result


def prepare_input(directory, task):
    # Live report illustrations resolve their project cache beside the YAML.
    # Only copy once so timed rounds share the worker's own warmed cache.
    card = directory / ("components.json" if "report" in task else "input.yaml")
    if not card.exists():
        sources = task["report"] if "report" in task else {card.name: task["yaml"]}
        for name, content in sources.items():
            (directory / name).write_text(content, encoding="utf-8")
    return card


def worker(code):
    # Keep JSON transport separate from any console output from the plotting engine.
    channel = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str(code))
    start = time.perf_counter_ns()
    import jarvisplot
    import matplotlib
    from jarvisplot.version import get_version
    from jarvisplot.core import JarvisPLOT
    from jarvisplot.report.api import build_report

    import_ms = (time.perf_counter_ns() - start) / 1e6
    origin = Path(jarvisplot.__file__).resolve()
    if not origin.is_relative_to(code):
        raise RuntimeError(f"Imported the wrong build: {origin}")
    # Reports render their live YAML illustrations in a fresh python -m process.
    # Check its actual import as well as the isolated parent interpreter.
    nested = subprocess.check_output(
        [sys.executable, "-c", "import jarvisplot.report.publication_source as p; print(p.__file__)"],
        text=True,
    ).strip()
    if Path(nested).resolve() != origin.parent / "report" / "publication_source.py":
        raise RuntimeError(f"Report subprocess imported the wrong build: {nested}")
    print(json.dumps(dict(origin=str(origin), report_module=nested, cold_import_ms=import_ms,
                          version=get_version(), matplotlib=matplotlib.__version__,
                          source_sha256=digest(json.dumps(fingerprint(code)).encode()))),
          file=channel, flush=True)
    for line in sys.stdin:
        task = json.loads(line)
        directory = Path.cwd() / task["id"]
        directory.mkdir(exist_ok=True)
        report = "report" in task
        card = prepare_input(directory, task)
        out = directory / "plots"
        paths = [out / f"{name}.{fmt}" for name in task["names"] for fmt in task["formats"]]
        elapsed = 0
        for _ in range(task["count"]):
            for file in paths:
                file.unlink(missing_ok=True)
            start = time.perf_counter_ns()
            if report:
                build_report(card, out, both=True)
            else:
                JarvisPLOT(argv=[str(card)]).init()
            elapsed += time.perf_counter_ns() - start
            if not all(file.is_file() and file.stat().st_size for file in paths):
                raise RuntimeError(f"Missing output in {out}")
        record = dict(ms=elapsed / 1e6)
        if task.get("proof"):
            record["proof"] = proof(paths, report)
        try:
            import resource
            record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024)
        except ImportError:
            pass
        print(json.dumps(record), file=channel, flush=True)


def compare(samples):
    a, b = samples["release"], samples["candidate"]
    ratios = [y / x for x, y in zip(a, b)]
    ratio = median(b) / median(a)
    delta = [y - x for x, y in zip(a, b)]
    mad = median(abs(x - median(delta)) for x in delta)
    # A gate for repeatability, not a claim of statistical significance.
    enough = len(a) == len(b) and len(a) >= 6
    clear = abs(median(delta)) > mad / len(a) ** .5
    wins = sum(r <= 1 for r in ratios)
    status = "INCONCLUSIVE"
    if enough and clear:
        if ratio <= 1 and wins >= len(a) * 2 / 3:
            status = "PASS"
        elif ratio > 1 and len(a) - wins >= len(a) * 2 / 3:
            status = "FAIL"
    return dict(status=status, ratio=ratio, paired_differences_ms=delta, paired_mad_ms=mad,
                wins=wins, samples_ms=samples, medians_ms={k: median(v) for k, v in samples.items()})


def order_for_round(baselines, index):
    """Rotate through all six orderings in a three-build comparison."""
    from itertools import permutations

    orders = tuple(permutations([*baselines, "candidate"]))
    return orders[index % len(orders)]


def assess(samples, warm, matched, baselines):
    comparisons = {}
    for key in baselines:
        pair = compare({"release": samples[key], "candidate": samples["candidate"]})
        pair["visuals_match"] = matched and warm[key]["proof"] == warm["candidate"]["proof"]
        if not pair["visuals_match"]:
            pair["status"] = "FAIL"
        comparisons[BASELINES[key]] = pair
    # Keep the legacy release fields and expose each independent comparison.
    summary = dict(comparisons[RELEASE])
    summary["comparisons"] = comparisons
    summary["visuals_match"] = all(row["visuals_match"] for row in comparisons.values())
    statuses = {row["status"] for row in comparisons.values()}
    summary["status"] = "FAIL" if "FAIL" in statuses else "PASS" if statuses == {"PASS"} else "INCONCLUSIVE"
    return summary


def run(args, work, result):
    import matplotlib.font_manager  # noqa: F401
    import matplotlib
    from importlib.metadata import version

    result["environment"] = dict(python=sys.version, platform=platform.platform(), backend="Agg",
                                 dependencies={pkg: version(pkg) for pkg in (
                                     "matplotlib", "fonttools", "reportlab", "numpy", "pymupdf")})
    cards = inputs(work / "inputs", args.dpi)
    wheels = {"release": args.release, "candidate": args.candidate}
    if args.release_221:
        wheels["release221"] = args.release_221
    baselines = [key for key in BASELINES if key in wheels]
    if args.before:
        wheels["before"] = args.before
    procs = {}

    def read(key):
        line = procs[key].stdout.readline()
        if not line:
            raise RuntimeError(f"{key} worker exited. See {work / key / 'worker.log'}")
        return json.loads(line)

    def measure(key, task):
        print(json.dumps(task), file=procs[key].stdin, flush=True)
        return read(key)

    def save():
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    try:
        for key, wheel in wheels.items():
            folder = work / key
            folder.mkdir()
            code = unpack(wheel, folder / "package", release=BASELINES.get(key)) if wheel else ROOT
            mpl = folder / "mpl"
            mpl.mkdir()
            for file in Path(matplotlib.get_cachedir()).glob("fontlist*.json"):
                shutil.copyfile(file, mpl / file.name)
            env = dict(os.environ, JARVIS_HOME=str(folder / "home"), MPLCONFIGDIR=str(mpl),
                       MPLBACKEND="Agg", PYTHONPATH=str(code), PYTHONNOUSERSITE="1")
            with (folder / "worker.log").open("w") as log:
                procs[key] = subprocess.Popen(
                    [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", str(code)],
                    cwd=folder, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            meta = read(key)
            if key in baselines and meta["version"] != BASELINES[key][1:]:
                raise ValueError(f"Wrong release metadata: {meta}")
            if wheel:
                meta["wheel_sha256"] = digest(wheel.read_bytes())
            result["builds"][key] = meta
        for case in args.cases:
            for fmt in (("pdf",) if case == "report" else args.formats):
                task = workload(case, fmt, args.dpi, cards)
                key = task["id"]
                print(f"Measuring {key}", flush=True)
                warm = {k: measure(k, dict(task, count=1, proof=True)) for k in procs}
                samples = {k: [] for k in procs}
                if "before" in procs:
                    # Historical context only. Keep the actual gate strictly paired.
                    samples["before"].append(measure("before", task)["ms"])
                peaks = {k: [] for k in procs}
                matched = True
                for i in range(args.rounds * 2):
                    # Verify the actual timed outputs at each decision boundary.
                    # PDF rasterization and PNG decoding occur outside elapsed.
                    verify = i + 1 in (args.rounds, 2 * args.rounds)
                    for k in order_for_round(baselines, i):
                        measured = measure(k, dict(task, proof=verify))
                        if verify:
                            matched &= measured["proof"] == warm[k]["proof"]
                        samples[k].append(measured["ms"])
                        peaks[k].append(measured.get("peak_rss_bytes"))
                    if verify:
                        summary = assess(samples, warm, matched, baselines)
                        if summary["status"] != "INCONCLUSIVE":
                            break
                summary.update(workload={k: v for k, v in task.items() if k not in ("yaml", "report")},
                               warmup=warm, peak_rss_bytes=peaks)
                result["results"][key] = summary
                save()
                ratios = {version: round(item["ratio"], 4) for version, item in summary["comparisons"].items()}
                print(key, summary["status"], ratios, "visuals", summary["visuals_match"], flush=True)
    finally:
        for proc in procs.values():
            proc.stdin.close()
        for proc in procs.values():
            proc.wait()
    verdicts = {item["status"] for item in result["results"].values()}
    complete = set(args.cases) == set(CASES) and set(args.formats) == set(FORMATS)
    result["status"] = ("FAIL" if "FAIL" in verdicts else "PASS" if complete and verdicts == {"PASS"}
                        else "INCONCLUSIVE")
    save()
    return 0 if result["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="Trusted v2.2.0 wheel")
    parser.add_argument("--release-221", type=Path, help="Also gate against a trusted v2.2.1 wheel")
    parser.add_argument("--candidate", type=Path, help="Candidate wheel, defaults to this source tree")
    parser.add_argument("--before", type=Path, help="Optional pre-change wheel for a single reference sample")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--dpi", type=int, default=96)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    args = parser.parse_args()
    if args.rounds < 6 or args.dpi <= 0:
        parser.error("Use at least six paired rounds and a positive DPI.")
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="plot-comparison-", dir=args.out.parent))
    os.environ.update(MPLCONFIGDIR=str(work / "mpl"), JARVIS_HOME=str(work / "home"), MPLBACKEND="Agg")
    result = dict(status="INCONCLUSIVE", artifacts=str(work), builds={}, results={})
    try:
        return run(args, work, result)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        result.update(status="FAIL", error=str(exc))
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]))
    else:
        sys.exit(main())
