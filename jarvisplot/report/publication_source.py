"""Render local publication YAML and expose its original PDFs to the Report layout."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .diagnostics import Diagnostic, ReportFailure
from .vector_source import VectorSource


def load_publication_sources(requests):
    """Batch sources by YAML and view, retaining the original YAML directory."""
    batches = defaultdict(list)
    for source_id, path, spec in requests:
        batches[path, spec["view"]].append((source_id, spec))

    layouts = {}
    for (path, view), sources in batches.items():
        selections = [
            {"figure": spec["figure"], "orientation": spec.get("orientation")}
            for _, spec in sources
        ]
        with TemporaryDirectory(prefix="jarvisplot-report-source-") as directory:
            out = Path(directory)
            result = subprocess.run(
                [sys.executable, "-m", __name__, str(path), str(out), view],
                input=json.dumps(selections),
                env={**os.environ, "MPLBACKEND": "Agg", "NO_COLOR": "1"},
                capture_output=True,
                text=True,
            )
            if result.returncode:
                detail = result.stderr.strip()
                raise ReportFailure(
                    (
                        Diagnostic(
                            "REPORT_FIGURE_SOURCE",
                            f"Could not render publication figures from {path.name}.\n{detail}",
                            source=str(path),
                        ),
                    )
                )
            for number, (source_id, spec) in enumerate(sources, 1):
                pdf = out / f"figure-{number}.pdf"
                if not pdf.is_file():
                    raise ReportFailure(
                        (
                            Diagnostic(
                                "REPORT_FIGURE_SOURCE",
                                f"Figure {spec['figure']!r} did not produce a PDF.",
                                source=str(path),
                            ),
                        )
                    )
                layouts[source_id] = VectorSource(path, pdf.read_bytes())
    return layouts


def _render(path, out, view, selections):
    from ..core import JarvisPLOT
    from ..Figure.style_runtime import normalize_style_tokens

    class PublicationRender(JarvisPLOT):
        def parser_yaml(self, file):
            super().parser_yaml(file)
            config = self.yaml.config
            figures = []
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
                figure.pop("agent_output", None)
                frame = figure.setdefault("frame", {})
                frame["publication_guides"] = view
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

    argv = [path]
    if view != "artwork":
        argv.append("--design")
    PublicationRender(argv=argv).init()


if __name__ == "__main__":
    _render(*sys.argv[1:], json.load(sys.stdin))
