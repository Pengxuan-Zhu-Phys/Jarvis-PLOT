"""Place a single print-sized PDF as a vector form on a Report sheet."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from .diagnostics import Diagnostic, ReportFailure
from .ops import PDFOp


@dataclass(frozen=True)
class VectorSource:
    path: Path
    content: bytes

    def operations(self, width, height, fonts, view):
        import fitz

        try:
            with fitz.open(stream=self.content, filetype="pdf") as document:
                if not document.is_pdf or document.needs_pass or len(document) != 1:
                    raise ValueError("expected one unencrypted PDF page")
                page = document[0]
                if page.rotation or not page.get_contents():
                    raise ValueError("expected an unrotated, nonempty PDF page")
                w, h = page.rect.width, page.rect.height
                if abs(w - width) > 0.001 or abs(h - height) > 0.001:
                    raise ValueError(
                        f"source is {w:g} × {h:g} pt, allocation is {width:g} × {height:g} pt"
                    )
        except (RuntimeError, ValueError, fitz.FileDataError) as exc:
            raise ReportFailure(
                [Diagnostic("REPORT_FIGURE_SOURCE", str(exc), source=str(self.path))]
            ) from exc
        return (PDFOp(self.content, 0, 0, width, height),)

    def dimensions(self, components):
        raise ReportFailure(
            [
                Diagnostic(
                    "REPORT_FIGURE_SOURCE",
                    "A PDF has no component card.",
                    source=str(self.path),
                )
            ]
        )

    def axis_rows(self, panels):
        raise ReportFailure(
            [
                Diagnostic(
                    "REPORT_FIGURE_SOURCE",
                    "A PDF has no axis card.",
                    source=str(self.path),
                )
            ]
        )


def load_pdf(path, frame):
    try:
        return VectorSource(path, path.read_bytes())
    except OSError as exc:
        raise ReportFailure(
            [Diagnostic("REPORT_FIGURE_SOURCE", str(exc), source=str(path))]
        ) from exc


def place_vectors(canvas, data):
    """ReportLab owns the sheet. PyMuPDF imports original PDF resources without rasterization."""
    placements = getattr(canvas, "_jarvis_vectors", ())
    if not placements:
        return data
    import fitz

    with fitz.open(stream=data, filetype="pdf") as book:
        for index, x, y, right, bottom, op in placements:
            page = book[index]
            top = page.rect.height - y
            bounds = fitz.Rect(x, top, right, page.rect.height - bottom)
            with fitz.open(stream=op.content, filetype="pdf") as src:
                page.show_pdf_page(bounds, src, 0, keep_proportion=True)
        return book.tobytes(garbage=3, deflate=True)
