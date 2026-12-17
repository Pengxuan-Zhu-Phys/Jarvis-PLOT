"""Rasterize each figure on its own content-sized page.

The page origin is the content origin, so the crop is not taken from a
fractional page margin. Four pixels per point is the reference scale.
A pixmap that rounds one pixel past that size is cropped from the origin.
It is not resampled. PyMuPDF is imported only while writing the images.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

from ..diagnostics import Diagnostic, ReportFailure

FIGURE_PNG_SCALE = 4


def figure_pngs(plan) -> dict[str, bytes]:
    """Return ``figures/{cid}.png`` bytes for every figure on the plan."""
    source = plan.paint or plan.blocks
    figures = [block for block in source if block.type == "figure"]
    if not figures:
        return {}
    images: dict[str, bytes] = {}
    for block in figures:
        images[f"figures/{block.cid}.png"] = _raster(plan.fonts, block)
    return images


def _raster(fonts, block: Any) -> bytes:
    from reportlab.pdfgen.canvas import Canvas

    width = float(block.w)
    height = float(block.measured.content_h)
    if width <= 0 or height <= 0:
        raise ReportFailure((Diagnostic(
            "REPORT_OUTPUT",
            f"{block.cid} has no content area to rasterize.",
            cid=block.cid,
            unit="pt",
        ),))
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(width, height), invariant=True, pageCompression=0)
    pdf.translate(0, height)
    from .pdf import paint_operations

    paint_operations(pdf, fonts, block.measured.operations)
    pdf.save()
    try:
        import fitz
    except ImportError as exc:
        raise ReportFailure((Diagnostic(
            "REPORT_OUTPUT",
            "Figure PNG export requires PyMuPDF. Reinstall JarvisPLOT with its dependencies.",
        ),)) from exc
    from ..vector_source import place_vectors
    document = fitz.open(stream=place_vectors(pdf, buffer.getvalue()), filetype="pdf")
    try:
        pixmap = document[0].get_pixmap(matrix=fitz.Matrix(FIGURE_PNG_SCALE, FIGURE_PNG_SCALE), alpha=False)
    finally:
        document.close()
    target_w = _pixels(width)
    target_h = _pixels(height)
    if pixmap.width == target_w and pixmap.height == target_h:
        return pixmap.tobytes("png")
    if pixmap.width < target_w or pixmap.height < target_h:
        raise ReportFailure((Diagnostic(
            "REPORT_OUTPUT",
            f"{block.cid} raster is smaller than the content canvas.",
            cid=block.cid,
            expected=f"{target_w} x {target_h}",
            actual=f"{pixmap.width} x {pixmap.height}",
            unit="px",
        ),))
    from PIL import Image

    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    cropped = image.crop((0, 0, target_w, target_h))
    if cropped.size != (target_w, target_h):
        raise ReportFailure((Diagnostic(
            "REPORT_OUTPUT",
            f"{block.cid} crop does not match the content canvas.",
            cid=block.cid,
            expected=f"{target_w} x {target_h}",
            actual=f"{cropped.size[0]} x {cropped.size[1]}",
            unit="px",
        ),))
    out = BytesIO()
    cropped.save(out, format="PNG")
    return out.getvalue()


def _pixels(points: float) -> int:
    scaled = points * FIGURE_PNG_SCALE
    pixels = int(round(scaled))
    if abs(scaled - pixels) > 1e-6:
        raise ReportFailure((Diagnostic(
            "REPORT_OUTPUT",
            "The figure canvas does not land on a whole pixel at 4 px/pt.",
            expected=pixels,
            actual=scaled,
            unit="px",
        ),))
    return pixels
