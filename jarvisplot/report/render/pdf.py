"""Paint drawing operations onto an A4 PDF page.

Print and Design use the same placed blocks. Design overlays are painted
outside the report-content markers, so they cannot move the body.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

from ..ops import AlphaOp, CircleOp, ClipOp, PDFOp, ImageOp, LineOp, PathOp, RectOp, TextOp


def render_pdf(plan, *, design: bool, title: str, bookmarks: bool = True, full_frame: bool = False, manual: str | None = None) -> bytes:
    from reportlab.pdfgen.canvas import Canvas

    buffer = BytesIO()
    frame = plan.frame
    pdf = Canvas(buffer, pagesize=(frame.paper_w, frame.paper_h), invariant=True, pageCompression=1)
    pdf.setTitle(title)
    pdf.setAuthor("Jarvis-PLOT")
    paint_sheet(pdf, plan, design=design, bookmarks=bookmarks, full_frame=full_frame, manual=manual)
    pdf.showPage()
    pdf.save()
    from ..vector_source import place_vectors

    return place_vectors(pdf, buffer.getvalue())


def render_pages(plans, *, design: bool, title: str) -> bytes:
    """Paint explicit sheets into one PDF using a common A4 frame."""
    from reportlab.pdfgen.canvas import Canvas

    from ..vector_source import place_vectors

    frame = plans[0].frame
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(frame.paper_w, frame.paper_h), invariant=True, pageCompression=1)
    pdf.setTitle(title)
    pdf.setAuthor("Jarvis-PLOT")
    for index, plan in enumerate(plans, 1):
        key = f"sheet-{index}"
        pdf.bookmarkPage(key)
        pdf.addOutlineEntry(plan.document.title, key)
        paint_sheet(pdf, plan, design=design, full_frame=False, manual=None, bookmarks=True,
                    bookmark_prefix=key + "/", bookmark_level=1)
        pdf.showPage()
    pdf.save()
    return place_vectors(pdf, buffer.getvalue())


def paint_sheet(pdf, plan, *, design: bool, bookmarks: bool, full_frame: bool, manual: str | None, sheet: int = 1, total: int = 1, blocks=None, bookmark_prefix: str = "", bookmark_level: int = 0) -> None:
    rows = plan.blocks if blocks is None else blocks
    # The frozen plan is the validated operation tuple. Samples pass their own rows.
    body = plan.paint if blocks is None and getattr(plan, "paint", ()) else rows
    frame = plan.frame
    frozen = getattr(plan, "sheet", None)
    pdf.saveState()
    pdf.translate(frame.margin_x, frame.paper_h - frame.margin_y)
    _prime_fonts(pdf, plan.fonts)
    if frozen is not None:
        if design:
            pdf.saveState()
            paint_operations(pdf, plan.fonts, frozen.underlay)
            pdf.restoreState()
        paint_operations(pdf, plan.fonts, frozen.furniture)
    pdf.addLiteral("% BEGIN REPORT CONTENT")
    if bookmarks:
        _bookmarks(pdf, frame, rows, bookmark_prefix, bookmark_level)
    paint_blocks(pdf, plan.fonts, body)
    pdf.addLiteral("% END REPORT CONTENT")
    if design and frozen is not None:
        pdf.saveState()
        paint_operations(pdf, plan.fonts, frozen.annotations)
        pdf.restoreState()
    pdf.restoreState()


def sample_layers(plan, rows, height: float, design: bool):
    """Compose one sample before it is painted. Painting does not call this."""
    from ..page_layout import make_env
    from ..render.guides import annotation_operations, design_operations

    frame = plan.frame
    env = make_env(plan.page, frame, plan.fonts, plan.ruler, 1, 1, content_h=height, full_frame=False)
    if not design:
        return (), (), ()
    return (
        design_operations(plan.page, env, rows, rulers=False),
        design_operations(plan.page, env, rows, grid=False, rulers=True),
        annotation_operations(plan.page, env, rows),
    )


def paint_sample(pdf, plan, rows, top: float, height: float, design: bool, layers) -> None:
    """Paint one sample from layers composed before this call.

    ``layers`` is required. This function does not measure or compose.
    """
    frame = plan.frame
    underlay, rulers, annotations = layers if design else ((), (), ())
    pdf.saveState()
    pdf.translate(0, -top)
    if design:
        pdf.saveState()
        if abs(height - frame.content_h) > 1e-6:
            clip = pdf.beginPath()
            clip.rect(-frame.margin_x, -height - 0.4, frame.paper_w, height + 0.8)
            pdf.clipPath(clip, stroke=0, fill=0)
        paint_operations(pdf, plan.fonts, underlay)
        pdf.restoreState()
        pdf.saveState()
        paint_operations(pdf, plan.fonts, rulers)
        pdf.restoreState()
    pdf.addLiteral("% BEGIN REPORT CONTENT")
    paint_blocks(pdf, plan.fonts, rows)
    pdf.addLiteral("% END REPORT CONTENT")
    if design:
        pdf.saveState()
        paint_operations(pdf, plan.fonts, annotations)
        pdf.restoreState()
    pdf.restoreState()


def paint_blocks(pdf, fonts, blocks) -> None:
    for block in blocks:
        if block.type == "columns" or not block.measured.operations:
            continue
        pdf.saveState()
        pdf.translate(block.x, -block.y)
        paint_operations(pdf, fonts, block.measured.operations)
        pdf.restoreState()


def paint_operations(pdf, fonts, operations, ox: float = 0.0, oy: float = 0.0) -> None:
    for operation in operations:
        _paint(pdf, fonts, operation, ox, oy)


def _paint(pdf, fonts, operation: Any, ox: float, oy: float) -> None:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader

    if isinstance(operation, TextOp):
        face = operation.registered or fonts.face(operation.font).registered
        ascent = fonts.ascent_of(operation.font, operation.size, registered=operation.registered)
        pdf.setFillColor(HexColor(operation.color))
        pdf.setFont(face, operation.size)
        if operation.vertical:
            pdf.saveState()
            pdf.translate(ox + operation.x, -(oy + operation.y))
            pdf.rotate(90)
            pdf.drawString(0, -ascent, operation.text)
            pdf.restoreState()
        else:
            pdf.drawString(ox + operation.x, -(oy + operation.y) - ascent, operation.text)
        return
    if isinstance(operation, LineOp):
        pdf.setStrokeColor(HexColor(operation.color))
        pdf.setLineWidth(operation.stroke)
        pdf.setDash(*operation.dash) if operation.dash else pdf.setDash()
        pdf.line(ox + operation.x0, -(oy + operation.y0), ox + operation.x1, -(oy + operation.y1))
        pdf.setDash()
        return
    if isinstance(operation, RectOp):
        if operation.fill:
            pdf.setFillColor(HexColor(operation.fill))
        if operation.stroke:
            pdf.setStrokeColor(HexColor(operation.stroke))
            pdf.setLineWidth(operation.stroke_width)
        pdf.setDash(*operation.dash) if operation.dash else pdf.setDash()
        pdf.rect(ox + operation.x, -(oy + operation.y + operation.h), operation.w, operation.h, stroke=1 if operation.stroke else 0, fill=1 if operation.fill else 0)
        pdf.setDash()
        return
    if isinstance(operation, PathOp):
        path = pdf.beginPath()
        for index, (x, y) in enumerate(operation.points):
            (path.lineTo if index else path.moveTo)(ox + x, -(oy + y))
        if operation.close:
            path.close()
        if operation.fill:
            pdf.setFillColor(HexColor(operation.fill))
        pdf.setStrokeColor(HexColor(operation.color))
        pdf.setLineWidth(operation.stroke)
        pdf.setDash(*operation.dash) if operation.dash else pdf.setDash()
        pdf.drawPath(path, stroke=1, fill=bool(operation.fill))
        pdf.setDash()
        return
    if isinstance(operation, CircleOp):
        if operation.fill:
            pdf.setFillColor(HexColor(operation.fill))
        if operation.stroke:
            pdf.setStrokeColor(HexColor(operation.stroke))
            pdf.setLineWidth(operation.stroke_width)
        pdf.circle(ox + operation.cx, -(oy + operation.cy), operation.radius, stroke=1 if operation.stroke else 0, fill=1 if operation.fill else 0)
        return
    if isinstance(operation, PDFOp):
        if not hasattr(pdf, "_jarvis_vectors"):
            pdf._jarvis_vectors = []
        x, y = pdf.absolutePosition(ox + operation.x, -(oy + operation.y))
        right, bottom = pdf.absolutePosition(ox + operation.x + operation.w, -(oy + operation.y + operation.h))
        pdf._jarvis_vectors.append((pdf.getPageNumber() - 1, x, y, right, bottom, operation))
        return
    if isinstance(operation, ImageOp):
        pdf.drawImage(ImageReader(operation.path), ox + operation.x, -(oy + operation.y + operation.h), operation.w, operation.h, mask="auto", preserveAspectRatio=True, anchor="nw")
        return
    if isinstance(operation, ClipOp):
        pdf.saveState()
        path = pdf.beginPath()
        path.rect(ox + operation.x, -(oy + operation.y + operation.h), operation.w, operation.h)
        pdf.clipPath(path, stroke=0, fill=0)
        paint_operations(pdf, fonts, operation.operations, ox, oy)
        pdf.restoreState()
        return
    if isinstance(operation, AlphaOp):
        pdf.saveState()
        pdf.setFillAlpha(operation.alpha)
        paint_operations(pdf, fonts, operation.operations, ox, oy)
        pdf.restoreState()
        return
    raise TypeError(f"Unsupported drawing operation {type(operation).__name__}")


def _prime_fonts(pdf, fonts) -> None:
    """Draw each face once so both modes share font resource ids.

    The text is invisible and sits outside the report-content markers.
    """
    pdf.saveState()
    for alias in ("Title", "Body", "Semi", "Reg"):
        text = pdf.beginText(0, 0)
        text.setTextRenderMode(3)
        text.setFont(fonts.face(alias).registered, 1)
        text.textOut(" ")
        pdf.drawText(text)
    pdf.restoreState()


def _bookmarks(pdf, frame, blocks, prefix="", level=0) -> None:
    for block in blocks:
        key = prefix + block.cid
        pdf.bookmarkPage(key, fit="XYZ", left=frame.margin_x + block.x, top=frame.paper_h - frame.margin_y - block.y, zoom=0)
        pdf.addOutlineEntry(f"{block.cid}   {block.type}", key, level=level + (block.parent is not None))
