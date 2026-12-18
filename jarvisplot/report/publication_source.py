"""Render each publication figure once, then measure and overlay its design views."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .diagnostics import Diagnostic, ReportFailure
from .vector_source import VectorSource


def _rows(records, plan):
    """Keep card allocations distinct from native artist bounds in points."""
    labels = plan["guides"].get("labels", {})
    for cid, record in records.items():
        x, y, w, h = record["box"]
        parent = record.get("parent")
        label = labels.get(cid, labels.get(cid.rstrip("0123456789"), record["role"]))
        if parent:
            px, py, *_ = records[parent]["box"]
            x, y = x - px, y - py
            label = f"{label} / {parent}"
        col, row, width, height = record["allocation"]
        yield (
            cid,
            label,
            f"{col}  {row}",
            f"{width} × {height}",
            f"{x:.1f} / {y:.1f}",
            f"{w:.1f} × {h:.1f}",
            "/".join(f"{s:g}" for s in record.get("sizes", ())) or "–",
        )


@dataclass(frozen=True)
class PublicationSource(VectorSource):
    rows: tuple[tuple[str, ...], ...]

    def dimensions(self, components):
        by_id = {row[0]: row for row in self.rows}
        if components == ["*"] and by_id:
            return self.rows
        missing = [cid for cid in components if cid not in by_id]
        if missing:
            raise ReportFailure(
                [
                    Diagnostic(
                        "REPORT_FIGURE_SOURCE",
                        f"Unknown design component(s): {', '.join(missing)}. Select a layout, grid or components view.",
                        source=str(self.path),
                    )
                ]
            )
        return tuple(by_id[cid] for cid in components)


def load_publication_sources(requests):
    """Batch views of the same YAML figure and orientation onto one set of artists."""
    batches = defaultdict(dict)
    for source_id, path, spec in requests:
        key = spec["figure"], spec.get("orientation")
        batches[path].setdefault(key, []).append((source_id, spec["view"]))

    layouts = {}
    for path, sources in batches.items():
        selections = [
            {
                "figure": name,
                "orientation": orientation,
                "views": sorted({view for _, view in views}),
            }
            for (name, orientation), views in sources.items()
        ]
        with TemporaryDirectory(prefix="jarvisplot-report-source-") as directory:
            out = Path(directory)
            result = subprocess.run(
                [sys.executable, "-m", __name__, str(path), str(out)],
                input=json.dumps(selections),
                env={**os.environ, "MPLBACKEND": "Agg", "NO_COLOR": "1"},
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise ReportFailure(
                    [
                        Diagnostic(
                            "REPORT_FIGURE_SOURCE",
                            f"Could not render publication figures from {path.name}.\n{result.stderr.strip()}",
                            source=str(path),
                        )
                    ]
                )
            for number, views in enumerate(sources.values(), 1):
                for source_id, view in views:
                    stem = f"figure-{number}" + (
                        "" if view == "artwork" else f".{view}"
                    )
                    try:
                        content = (out / f"{stem}.pdf").read_bytes()
                        rows = (
                            ()
                            if view == "artwork"
                            else json.loads(
                                (out / f"{stem}.json").read_text(encoding="utf-8")
                            )
                        )
                    except (OSError, ValueError) as exc:
                        raise ReportFailure(
                            [
                                Diagnostic(
                                    "REPORT_FIGURE_SOURCE",
                                    f"Missing or invalid {source_id} output: {exc}",
                                    source=str(path),
                                )
                            ]
                        ) from exc
                    layouts[source_id] = PublicationSource(
                        path, content, tuple(map(tuple, rows))
                    )
    return layouts


def _render(path, out, selections):
    import matplotlib as mpl
    from ..core import JarvisPLOT
    from ..Figure.publication.guides import report_guides
    from ..Figure.style_runtime import normalize_style_tokens

    class PublicationRender(JarvisPLOT):
        def parser_yaml(self, file):
            super().parser_yaml(file)
            config = self.yaml.config
            figures = []
            self.views = {}
            for number, selection in enumerate(selections, 1):
                name = selection["figure"]
                matches = [
                    figure for figure in config["Figures"] if figure.get("name") == name
                ]
                if len(matches) != 1 or matches[0].get("enable") is False:
                    raise ValueError(f"Expected one enabled figure named {name!r}")
                figure = deepcopy(matches[0])
                if normalize_style_tokens(figure.get("style", ""))[:1] != [
                    "publication_2x1"
                ]:
                    raise ValueError(
                        f"Figure {name!r} must use the publication_2x1 family"
                    )
                figure["name"] = f"figure-{number}"
                self.views[figure["name"]] = selection["views"]
                figure.pop("agent_output", None)
                frame = figure.setdefault("frame", {})
                if selection["orientation"]:
                    frame.setdefault("axc", {})["orientation"] = selection[
                        "orientation"
                    ]
                figures.append(figure)
            config["Figures"] = figures
            output = config.get("output") or {}
            output.pop("agent_output", None)
            output.update(dir=out, formats=["pdf"], interaction=False)
            config["output"] = output

        def _figure_report_block(self, figobj, fig_name):
            # The native export is already complete. Reuse the same data, locators
            # and legend, including any random samples in the original layers.
            tables = {}
            for view in self.views[fig_name]:
                if view == "artwork":
                    continue
                stem = f"{fig_name}.{view}"
                with (
                    report_guides(figobj, view) as records,
                    mpl.rc_context({"savefig.bbox": None, "text.hinting": "none"}),
                ):
                    figobj.fig.savefig(Path(out) / f"{stem}.pdf", dpi=figobj.dpi)
                if view == "layout":
                    tables[stem] = [
                        (
                            cid,
                            item["label"],
                            item["position"],
                            item["size"].replace(" ", ""),
                            f"{item['box'].w:g} × {item['box'].h:g}",
                        )
                        for cid, item in records.items()
                    ]
                else:
                    tables[stem] = list(_rows(records, figobj._geometry["publication"]))
            return tables

        def _write_render_report(self, figures, *, failures):
            # Keep the inventories in the temporary render directory, never beside YAML.
            for tables in figures:
                for stem, rows in tables.items():
                    (Path(out) / f"{stem}.json").write_text(
                        json.dumps(rows), encoding="utf-8"
                    )

    PublicationRender(argv=[path, "--report"]).init()


if __name__ == "__main__":
    _render(*sys.argv[1:], json.load(sys.stdin))
