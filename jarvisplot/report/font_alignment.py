"""Draw the same glyphs at the same anchors with native and ink-aware layout."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from .contracts import validate_schema
from .diagnostics import Diagnostic, ReportFailure
from .jsonio import read_json
from .ops import PDFOp


def load_font_alignment(path, frame):
    card = read_json(path)
    validate_schema(card, "font-alignment.schema.json", str(path))
    return FontAlignment(path, card)


@dataclass(frozen=True)
class FontAlignment:
    path: Path
    card: dict

    def dimensions(self, components):
        raise ReportFailure(
            [
                Diagnostic(
                    "REPORT_FIGURE_SOURCE",
                    "A font comparison has no component or axis table.",
                    source=str(self.path),
                )
            ]
        )

    def axis_rows(self, panels):
        return self.dimensions(panels)

    def operations(self, width, height, fonts, view):
        # The Report format supplies the physical canvas. Keep the two rows
        # together in one vector form so that export never rescales either one.
        from matplotlib import rc_context
        from matplotlib.figure import Figure

        with rc_context(
            {
                "text.hinting": "none",
                "text.usetex": False,
                "pdf.fonttype": 42,
                "savefig.bbox": None,
            }
        ):
            fig = Figure(figsize=(width / 72, height / 72), dpi=72)
            ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
            ax.set_axis_off()
            self._draw(ax, width, height)
            data = BytesIO()
            fig.savefig(data, format="pdf", metadata={"CreationDate": None})
        return (PDFOp(data.getvalue(), 0, 0, width, height),)

    def _draw(self, ax, width, height):
        from ..Figure.ink import align_text

        card = self.card
        header = 26
        pitch = (height - header) / 2
        ax.axhspan(header + pitch, height, color=card["highlight"], lw=0)
        ax.axhline(header, color="#B5C6DB", lw=0.6)

        def label(x, y, text, ha="left", size=8, color="#445E80"):
            align_text(
                ax.text(
                    x,
                    y,
                    text,
                    ha=ha,
                    va="center",
                    fontsize=size,
                    family="DejaVu Sans",
                    weight="bold",
                    color=color,
                )
            )

        label(10, header / 2, "Rendering")
        for column in card["columns"]:
            label(column["x"], header / 2, column["title"], column["samples"][0]["ha"])

        for row, name in enumerate(("Matplotlib", "Jarvis-PLOT")):
            y = header + (row + 0.5) * pitch
            label(10, y, name, size=11, color="#1553AE" if row else "#445E80")
            for column in card["columns"]:
                x = column["x"]
                ax.plot(
                    [x, x],
                    [y - 22, y + 22],
                    color=card["guide"],
                    lw=0.6,
                    ls="--" if column["samples"][0]["ha"] == "center" else "-",
                )
                for sample in column["samples"]:
                    ha, va = sample["ha"], sample["va"]
                    anchor = y + sample["dy"]
                    left, right = {
                        "left": (-6, 92),
                        "center": (-45, 45),
                        "right": (-110, 6),
                    }[ha]
                    ax.plot(
                        [x + left, x + right],
                        [anchor, anchor],
                        color=card["guide"],
                        lw=0.6,
                        ls="--" if va == "center" else "-",
                    )
                    artist = ax.text(
                        x,
                        anchor,
                        sample["text"],
                        ha=ha,
                        va=va,
                        fontsize=sample["size"],
                        color=card["ink"],
                        family=sample.get("family", "DejaVu Sans"),
                        weight=sample.get("weight", "normal"),
                    )
                    # Only the lower sample uses Jarvis-PLOT's production hook.
                    if row:
                        align_text(artist)
