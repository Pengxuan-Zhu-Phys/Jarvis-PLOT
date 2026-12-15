"""Component manual built by the production layout engine.

Samples are slices of the measured plan. Print and Design reuse those
coordinates. The manual does not keep a second renderer.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

from .contracts import PlacedBlock
from .diagnostics import Diagnostic, ReportFailure
from .export import layout_records, publish_bytes
from .jsonio import read_json, resolve_under
from .boxes import Box, as_dict, translate, union
from .editorial import PageBuilder, Sample, paint_pages
from .page_layout import compose_page, make_env
from .validate import LayoutValidator, body_marks, measured_blocks
from .resources import fixture_root

_CHROME = "manual-chrome.json"


def build_manual(spec_path: Path, out: Path, *, cid: str | None = None) -> dict[str, Any]:
    spec = read_json(spec_path)
    report_path = resolve_under(spec_path.parent, spec["report"], source=str(spec_path), pointer="/report", root=spec_path.resolve().parent.parent)
    chrome = read_json(fixture_root() / _CHROME)
    from .api import prepare

    plan = prepare(report_path)
    plates = spec["plates"]
    _require_coverage(plates, plan.blocks, spec_path)
    index = {item: number for number, plate in enumerate(plates, start=2) for item in _ids(plate)}
    if cid is not None and cid not in index:
        raise ReportFailure((Diagnostic(
            "REPORT_MANUAL",
            f"Unknown component {cid}.",
            source=str(spec_path),
            actual=cid,
            expected=sorted(index),
        ),))
    by = {block.cid: block for block in plan.blocks}
    total = 1 + len(plates) + len(chrome["report_pages"])
    from reportlab.pdfgen.canvas import Canvas

    state = _State(plan, chrome, by, plates, index, total)
    state.cover()
    proofs = [state.plate(number, plate) for number, plate in enumerate(plates, start=2)]
    for number, page in enumerate(chrome["report_pages"], start=len(plates) + 2):
        state.report_page(page["design"], number, page["section"], page["title"])
    pages = tuple(state.pages)
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(plan.frame.paper_w, plan.frame.paper_h), invariant=True, pageCompression=1)
    pdf.setTitle("Jarvis-PLOT  /  Component Manual")
    pdf.setAuthor("Jarvis-PLOT")
    paint_pages(pdf, pages, plan.frame, plan.fonts, plan)
    pdf.save()
    from .vector_source import place_vectors

    manual_bytes = place_vectors(pdf, buffer.getvalue())
    payload = {
        "index": index,
        "sheets": [{"id": page.key, "occurrences": page.records} for page in pages],
        "plates": proofs,
        "report": layout_records(plan.blocks, plan.fonts),
    }
    files = {
        out / "JarvisPLOT-Component-Manual.pdf": manual_bytes,
        out / "manual.layout.json": (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }
    names = ["JarvisPLOT-Component-Manual.pdf", "manual.layout.json"]
    if cid:
        files[out / f"JarvisPLOT-{cid}.pdf"] = _extract_cid(manual_bytes, index[cid])
        names.append(f"JarvisPLOT-{cid}.pdf")
    publish_bytes(files)
    return {"pages": total, "cids": len(by), "outputs": names, "directory": str(out)}


class _State:
    def __init__(self, plan, chrome, by, plates, index, total):
        self.pages = []
        self.plan = plan
        self.chrome = chrome
        self.by = by
        self.plates = plates
        self.index = index
        self.total = total
        self.colors = chrome["colors"]
        self.fonts = chrome["fonts"]
        self.frame = plan.frame

    def cover(self) -> None:
        spec = self.chrome["cover"]
        self._open(1, "Component index", "cover")
        ink, blue, rose, slate, navy = self._palette()
        self._text(0, 17, spec["title"], spec["title_size"], self.fonts["title"], ink)
        types = len({block.type for block in self.by.values()})
        self._text(344, 23, f"{types} TYPES   /   {len(self.by)} CIDs", spec["count_size"], self.fonts["semi"], blue)
        self._text(0, 62, spec["note"], 10, self.fonts["body"], ink, spec["note_limit"])
        self._text(387, 62, spec["badge"], 9, self.fonts["semi"], rose)
        hero = _hero(self.plates, self.by)
        if hero is not None:
            rows, height = _extract(hero, self.plan.blocks, self.frame.gutter)
            if height > spec["hero_max"]:
                raise ReportFailure((Diagnostic("REPORT_MANUAL", "The cover figure exceeds its band.", actual=height, unit="pt"),))
            self._sample(rows, spec["hero_top"], height, False)
            for row in rows:
                if row.type != "figure":
                    continue
                source = self.plan.document.sources.get(row.measured.source or "", {})
                caption = row.cid if "r" not in source else f"{row.cid}   /   r = {source['r']}"
                self._text(row.x, 236, caption, 8, self.fonts["semi"], blue)
        self._rule(spec["rule_y"], color=navy, stroke=0.9)
        for x, label in zip(spec["columns"], spec["headings"]):
            self._text(x, spec["heading_y"], label, 7.6, self.fonts["semi"], slate)
        entries = [(plate["name"], plate["role"], "  ".join(_ids(plate))) for plate in self.plates]
        entries.extend((item["title"], "Full report" if not item["design"] else "Full report with guides", "ALL") for item in self.chrome["report_pages"])
        y = spec["index_top"]
        step = spec["index_span"] / len(entries)
        for number, (name, role, keys) in enumerate(entries, start=2):
            self._rule(y, color=self.colors["rule"] if number != len(self.plates) + 2 else navy)
            self._text(0, y + 7, f"{number:02}", 9, self.fonts["semi"], rose)
            self._text(43, y + 6, name, 11, self.fonts["title"], ink)
            self._text(215, y + 7, role, 9.5, self.fonts["body"], ink, spec["role_limit"])
            self._text(344, y + 7, keys, 8.3, self.fonts["reg"], blue)
            self._jump(f"page{number}", 0, y, self.frame.content_w, step)
            y += step
        self._rule(y)
        self._text(0, spec["footer_y"], spec["footer_note"], 8.6, self.fonts["body"], slate)
        self.pages.append(self.page.finish())

    def plate(self, number: int, plate: dict[str, Any]) -> dict[str, Any]:
        spec = self.chrome["plate"]
        keys = _ids(plate)
        rows, height = _extract(plate, self.plan.blocks, self.frame.gutter)
        self._open(number, plate["name"] + "   /   " + " ".join(keys), "plate")
        ink, blue, rose, slate, navy = self._palette()
        self._text(0, 15, plate["name"], spec["title_size"], self.fonts["title"], ink)
        self._text(344, 21, plate["role"], spec["role_size"], self.fonts["body"], blue, self.frame.content_w - 344)
        self._text(0, spec["note_y"], plate["note"], 9.7, self.fonts["body"], slate, self.frame.content_w)
        self._text(0, spec["id_y"], "  ".join(keys), 8.3, self.fonts["semi"], rose)
        origin = _origin(plate, self.by, self.plan)
        self._text(172, spec["id_y"], origin, 8.2, self.fonts["reg"], blue, self.frame.content_w - 172)
        self._rule(spec["rule_y"])
        extra = min(spec["extra_cap"], max(0, (spec["band_bias"] - height) * spec["extra_scale"]))
        print_top = spec["sample_top"] + extra
        design_top = print_top + height + spec["design_gap"] + extra
        self._text(0, spec["label_y"], spec["print_label"], 8.5, self.fonts["semi"], self.colors["teal"])
        self._text(430, spec["label_y"], spec["actual"], 7.5, self.fonts["semi"], slate)
        self._sample(rows, print_top, height, False)
        self._side_card(plate, rows, print_top, height)
        self._text(0, design_top - 38, spec["design_label"], 8.5, self.fonts["semi"], rose)
        self._text(344, design_top - 38, spec["ticks"], 7.4, self.fonts["reg"], slate)
        self._sample(rows, design_top, height, True)
        self._details(plate, rows, design_top + height + spec["details_gap"])
        self.pages.append(self.page.finish())
        return {
            "page": number,
            "focus": keys,
            "source": origin,
            "print_top": print_top,
            "design_top": design_top,
            "height": height,
            "rows": layout_records(rows, self.plan.fonts),
        }

    def report_page(self, design: bool, number: int, section: str, title: str) -> None:
        self._open(number, title, section, furniture=False)
        self._sample(self.plan.blocks, 0, self.frame.content_h, design)
        self._bands(number, section)
        for block in self.plan.blocks:
            if block.type == "columns":
                continue
            self._jump(f"page{self.index[block.cid]}", block.x, block.y, block.w, block.h)
        self.pages.append(self.page.finish())

    def _open(self, number: int, title: str, section: str, furniture: bool = True) -> None:
        self.page = PageBuilder(self.frame, self.plan.fonts, number, f"page{number}", f"{number:02}   {title}")
        if furniture:
            self._bands(number, section)
            navy = self.colors["navy"]
            self._rule(0, color=navy, stroke=1.15)
            self._rule(self.frame.content_h, color=navy, stroke=1.15)

    def _bands(self, number: int, section: str) -> None:
        from .api import _occurrence_record

        env = make_env(self.plan.page, self.frame, self.plan.fonts, self.plan.ruler, number, self.total, manual=section)
        sheet = compose_page(self.plan.page, env, guides=False, report_id=self.plan.report_id)
        self.page.commands.append(sheet.furniture)
        self.page.records.extend(_occurrence_record(o) for o in sheet.occurrences)
        self.page.attach(sheet.marks)
        if number > 1:
            self._jump("page1", 0, -self.frame.margin_y, self.frame.content_w, self.frame.margin_y)

    def _sample(self, rows, top, height, design):
        from .api import _freeze, _occurrence_record

        page = self.page
        if top < 0 or top + height > self.frame.content_h:
            raise ReportFailure((Diagnostic("REPORT_MANUAL", "Sample exceeds the sheet.", sheet=page.number),))
        rows = measured_blocks(rows, self.plan.fonts)
        problems = LayoutValidator().check_body(rows, self.plan.fonts, self.plan.report_id)
        if problems:
            raise ReportFailure(tuple(replace(d, sheet=page.number) for d in problems))
        env = make_env(self.plan.page, self.frame, self.plan.fonts, self.plan.ruler,
                       page.number, self.total, content_h=height)
        sheet = compose_page(self.plan.page, env, rows, guides=design, furniture=False,
                             report_id=self.plan.report_id)
        layers = (sheet.grid, sheet.columns + sheet.rows, sheet.annotations)
        page.commands.append(Sample(_freeze(rows), top, height, design, layers))
        mode = "design" if design else "print"
        prefix = f"{page.key} / {mode}"
        marks = []
        slot = Box(0, top, self.frame.content_w, height, "body")
        for mark in (*body_marks(rows), *sheet.marks):
            segment = mark.segment
            if segment:
                x0, y0, x1, y1, width = segment
                segment = (x0, top + y0, x1, top + y1, width)
            marks.append(replace(mark, box=translate(mark.box, 0, top, "body"), segment=segment))
        page.attach(marks)
        body_ink = union([translate(m.box, 0, top, "body") for m in body_marks(rows)])
        page.records.append(dict(sheet=page.number, occurrence_id=prefix, parent_id=page.key,
                                 scope="sample", role="sample", mode=mode, space="body",
                                 allocation=as_dict(slot), content=as_dict(slot), ink=as_dict(body_ink)))
        included = {row.cid for row in rows}
        for record in layout_records(rows, self.plan.fonts):
            parent = record["parent"]
            record.update(sheet=page.number, scope="sample", occurrence_id=f"{prefix} / {record['cid']}",
                          parent_id=f"{prefix} / {parent}" if parent in included else prefix, mode=mode)
            record["y"] += top
            for field in ("ink", "content", "allocation"):
                if record[field]:
                    record[field]["y"] += top
            page.records.append(record)
        for item in sheet.occurrences:
            record = _occurrence_record(item)
            record["y"] += top
            for field in ("ink", "content", "allocation"):
                if record[field]:
                    record[field]["y"] += top
            page.records.append(record)

    def _details(self, plate: dict[str, Any], rows: tuple[PlacedBlock, ...], y: float) -> None:
        keys = _ids(plate)
        primary = [self.by[cid] for cid in keys]
        kind = primary[0].type
        room = self.frame.content_h - y
        if room < 61:
            raise ReportFailure((Diagnostic("REPORT_MANUAL", f"{keys[0]} needs more room for the comparison.", cid=keys[0], unit="pt"),))
        slate, blue, ink, navy = self.colors["slate"], self.colors["blue"], self.colors["ink"], self.colors["navy"]
        self._rule(y, color=navy, stroke=0.9)
        if kind == "columns":
            node = _find_node(self.plan.document.tree, keys[0])
            spans = () if node is None or node.spans is None else node.spans
            heights = primary[0].measured.child_heights
            fields = [
                (0, "CID", keys[0]),
                (60, "SPAN", " + ".join(str(span) for span in spans)),
                (172, "COLUMN HEIGHTS", " / ".join(str(int(item) if float(item).is_integer() else item) for item in heights)),
                (344, "ALLOCATED", primary[0].h),
                (430, "PAD", primary[0].measured.pad_bottom),
            ]
            for x, label, value in fields:
                self._text(x, y + 10, label, 7.3, self.fonts["semi"], slate)
                self._text(x, y + 24, str(value), 11, self.fonts["semi"], blue)
            bottom = y + 43
        else:
            full_bottom = y + 28 + 20 * len(primary)
            if room >= 185 and full_bottom <= 705:
                for x, label in zip((0, 64, 150, 235, 320, 405), ("CID", "COLUMNS", "WIDTH", "CONTENT", "PAD", "HEIGHT / PT")):
                    self._text(x, y + 10, label, 7.6, self.fonts["semi"], slate)
                for index, block in enumerate(primary):
                    start = 1 + int(block.x // self.frame.pitch_x)
                    end = start + int((block.w + self.frame.gutter) // self.frame.pitch_x) - 1
                    values = [block.cid, f"C{start:02}–C{end:02}", block.w, block.measured.content_h, block.measured.pad_bottom, block.h]
                    line = y + 27 + 20 * index
                    self._rule(line - 5)
                    for column, (x, value) in enumerate(zip((0, 64, 150, 235, 320, 405), values)):
                        face = self.fonts["semi"] if column in (0, 5) else self.fonts["reg"]
                        color = blue if column in (0, 5) else ink
                        shown = int(value) if isinstance(value, float) and float(value).is_integer() else value
                        self._text(x, line, str(shown), 9, face, color)
                bottom = full_bottom
            else:
                pitch = int(self.frame.pitch_x)
                slot = max(1, int(self.frame.columns / len(primary)))
                for index, block in enumerate(primary):
                    x = index * slot * pitch
                    pad = block.measured.pad_bottom
                    pad_label = int(pad) if float(pad).is_integer() else pad
                    self._text(x, y + 8, block.cid, 8.2, self.fonts["semi"], blue)
                    self._text(x, y + 23, f"{_whole(block.w)} × {_whole(block.h)} pt", 8.2, self.fonts["semi"], ink)
                    self._text(x, y + 37, f"pad {pad_label} pt", 7.2, self.fonts["reg"], slate)
                if kind == "figure" and len(primary) == 1:
                    cells = ((self.plan.document.excerpts.get(keys[0], {}).get("format") or {}).get("style") or {}).get("cells_high")
                    fields = []
                    if cells is not None:
                        fields.append((129, "CELLS HIGH", cells))
                    fields.append((258, "CANVAS / PT", _whole(primary[0].measured.content_h)))
                    fields.append((387, "HEIGHT / PT", _whole(primary[0].h)))
                    for x, label, value in fields:
                        self._text(x, y + 8, label, 7.5, self.fonts["semi"], slate)
                        self._text(x, y + 23, str(value), 10, self.fonts["semi"], blue)
                bottom = y + 51
        if bottom > 705:
            raise ReportFailure((Diagnostic(
                "REPORT_MANUAL",
                f"Insufficient room below {keys[0]}.",
                cid=keys[0],
                expected=705,
                actual=bottom,
                unit="pt",
            ),))
        self._text(0, 695 if bottom <= 671 else 701, plate["check"], 9.3, self.fonts["body"], slate)
        excerpt = self.plan.document.excerpts.get(keys[0], {})
        free = 681 - bottom
        if free >= 56:
            self._card(0, bottom, _encode(excerpt.get("format", {})), excerpt.get("origin", "format"), free)
            self._card(258, bottom, _encode(excerpt.get("content", {})), keys[0], free)

    def _card(self, x: float, y: float, lines: list[str], title: str, room: float) -> None:
        if not lines:
            return
        width = 255.0
        limit = width - 22
        step_cap = 9.0
        fitted, size = _fit_lines(self.plan.fonts, lines, self.fonts["reg"], limit, self.chrome["excerpt"]["size"])
        step = min(step_cap, max(size + 1.4, 7.6))
        capacity = max(1, int((min(120.0, room) - 28) / step))
        shown = list(fitted[:capacity])
        if not shown:
            return
        if len(fitted) > len(shown):
            shown[-1] = _ellipsis(self.plan.fonts, shown[-1], self.fonts["reg"], size, limit)
        ascent = self.plan.fonts.ascent(self.fonts["reg"], size)
        descent = self.plan.fonts.descent(self.fonts["reg"], size)
        last_top = 28 + (len(shown) - 1) * step
        ink_bottom = last_top + ascent - descent
        # The fill starts 3 pt below the card origin. Extend it 2 pt past the last glyph.
        height = max(16 + step * len(shown), ink_bottom - 1)
        region = Box(x, y + 3, width, height)
        self._fill(x, y + 3, width, height, self.colors["pale"])
        self._text(x + 11, y + 14, Path(str(title)).name, 7.8, self.fonts["semi"], self.colors["blue"], limit, region)
        for index, line in enumerate(shown):
            self._text(x + 11, y + 28 + index * step, line, size, self.fonts["reg"], self.colors["ink"], limit, region)

    def _side_card(self, plate: dict[str, Any], rows: tuple[PlacedBlock, ...], top: float, height: float) -> None:
        region = _empty_region(rows, self.frame.content_w, height)
        if region is None:
            return
        x, y, width, band = region
        excerpt = self.plan.document.excerpts.get(_ids(plate)[0], {})
        lines = _encode(excerpt.get("content") or excerpt.get("format") or {})
        if not lines or band < 36:
            return
        panel = min(width, 240)
        fitted, size = _fit_lines(self.plan.fonts, lines, self.fonts["reg"], panel, self.chrome["excerpt"]["side_size"])
        step = min(11.0, max(size + 1.6, 8.0))
        capacity = max(1, int((band - 22) / step))
        shown = list(fitted[:capacity])
        truncated = len(fitted) > len(shown)
        ascent = self.plan.fonts.ascent(self.fonts["reg"], size)
        descent = self.plan.fonts.descent(self.fonts["reg"], size)

        def ink_bottom(count: int) -> float:
            return 22 + (count - 1) * step + ascent - descent

        while shown and ink_bottom(len(shown)) > band:
            shown.pop()
            truncated = True
        if not shown:
            return
        if truncated:
            shown[-1] = _ellipsis(self.plan.fonts, shown[-1], self.fonts["reg"], size, panel)
        self._rule(top + y, x, panel, self.colors["blue"], 0.65)
        self._text(x, top + y + 7, "CARD", 8, self.fonts["semi"], self.colors["blue"])
        for index, line in enumerate(shown):
            self._text(x, top + y + 22 + index * step, line, size, self.fonts["reg"], self.colors["slate"], panel)

    def _palette(self):
        colors = self.colors
        return colors["ink"], colors["blue"], colors["rose"], colors["slate"], colors["navy"]

    def _text(self, x, y, value, size, font, color, limit=None, region=None):
        self.page.text(x, y, value, size, font, color, limit, region)

    def _rule(self, y, x=0, w=None, color=None, stroke=0.55):
        self.page.rule(x, y, self.frame.content_w if w is None else w, color or self.colors["rule"], stroke)

    def _fill(self, x, y, w, h, color):
        self.page.fill(x, y, w, h, color)

    def _jump(self, key, x, y, w, h):
        self.page.links.append((key, (x, -y - h, x + w, -y)))


def _ids(plate: dict[str, Any]) -> list[str]:
    return [cid for band in plate["rows"] for cid in band]


def _find_node(nodes, cid: str):
    for node in nodes:
        if node.cid == cid:
            return node
        for group in node.children or ():
            found = _find_node(group, cid)
            if found is not None:
                return found
    return None


def _require_coverage(plates, blocks, source: Path) -> None:
    focus = Counter(cid for plate in plates for cid in _ids(plate))
    body = Counter(block.cid for block in blocks)
    if focus != body:
        missing = list((body - focus).elements())
        extra = list((focus - body).elements())
        raise ReportFailure((Diagnostic(
            "REPORT_MANUAL",
            "Each body component needs exactly one primary comparison.",
            source=str(source),
            expected=missing or "one primary CID",
            actual=extra or missing,
        ),))
    known = set(body)
    for plate in plates:
        for key in ("before", "between", "after"):
            for cid in plate.get(key, []):
                if cid not in known:
                    raise ReportFailure((Diagnostic(
                        "REPORT_MANUAL",
                        f"Unknown context component {cid}.",
                        source=str(source),
                        cid=cid,
                    ),))


def _hero(plates, by) -> dict[str, Any] | None:
    chosen = None
    width = -1
    for plate in plates:
        for row in plate["rows"]:
            if row and all(by[cid].type == "figure" for cid in row) and len(row) > width:
                chosen = {"rows": [row]}
                width = len(row)
    return chosen


def _extract(plate: dict[str, Any], placed: tuple[PlacedBlock, ...], gutter: float) -> tuple[tuple[PlacedBlock, ...], float]:
    by = {block.cid: block for block in placed}
    bands: list[list[str]] = [[cid] for cid in plate.get("before", [])]
    for index, band in enumerate(plate["rows"]):
        if index:
            bands.extend([cid] for cid in plate.get("between", []))
        bands.append(list(band))
    bands.extend([cid] for cid in plate.get("after", []))

    def family(cid: str):
        yield by[cid]
        for item in placed:
            if item.parent == cid:
                yield from family(item.cid)

    samples: list[PlacedBlock] = []
    cursor = 0.0
    for band in bands:
        end = 0.0
        heights = []
        for cid in band:
            root = by[cid]
            if root.x < end - 1e-6:
                raise ReportFailure((Diagnostic("REPORT_MANUAL", f"{cid} overlaps another sample.", cid=cid, unit="pt"),))
            end = root.x + root.w
            for item in family(cid):
                samples.append(PlacedBlock(item.page, item.x, cursor + item.y - root.y, item.parent, item.column_index, item.order, item.lane, item.measured, item.geometry))
            heights.append(root.h)
        cursor += max(heights) + gutter
    return tuple(samples), cursor - gutter


def _origin(plate, by, plan) -> str:
    cid = _ids(plate)[0]
    block = by[cid]
    name = Path(block.measured.card.origin).name
    if block.type == "figure":
        return name + " / " + ", ".join(by[item].measured.source or "" for item in _ids(plate))
    return f"{name} / {block.measured.card.format_id}"


def _whole(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def _ellipsis(fonts, line: str, alias: str, size: float, limit: float) -> str:
    """Mark a cut excerpt without adding a line."""
    marker = "…"
    if line.endswith(marker):
        return line
    candidate = f"{line} {marker}"
    if fonts.width(candidate, alias, size) <= limit + 1e-6:
        return candidate
    return marker


def _encode(value: Any) -> list[str]:
    if not value:
        return []
    return json.dumps(value, ensure_ascii=False, indent=2).splitlines()


def _fit_lines(fonts, lines: list[str], alias: str, limit: float, size: float) -> tuple[list[str], float]:
    """Wrap excerpts at the card's declared size. Mark omissions separately."""
    if size <= 0:
        raise ReportFailure((Diagnostic("REPORT_INVALID_FIELD", "Excerpt size must be positive."),))
    return [piece for line in lines if line for piece in _break_line(fonts, line, alias, size, limit)], size


def _break_line(fonts, line: str, alias: str, size: float, limit: float) -> list[str]:
    if fonts.width(line, alias, size) <= limit + 1e-6:
        return [line]
    pieces: list[str] = []
    current = ""
    for char in line:
        trial = current + char
        if current and fonts.width(trial, alias, size) > limit + 1e-6:
            pieces.append(current)
            current = char
        else:
            current = trial
    if current:
        pieces.append(current)
    return pieces or [line]


def _empty_region(rows, width: float, height: float):
    boxes = [(row.x, row.y, row.w, row.h) for row in rows]
    if not boxes:
        return None

    def clear(x: float, y: float, w: float, h: float) -> bool:
        return all(x + w <= left or left + box_w <= x or y + h <= top or top + box_h <= y for left, top, box_w, box_h in boxes)

    gap = 8.0
    left = min(box[0] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    if left >= 210 and clear(gap, gap, left - 2 * gap, max(0, height - 2 * gap)):
        return gap, gap, left - 2 * gap, height - 2 * gap
    room = width - right
    if room >= 210 and clear(right + gap, gap, room - 2 * gap, max(0, height - 2 * gap)):
        return right + gap, gap, room - 2 * gap, height - 2 * gap
    return None


def _extract_cid(source: bytes, page_number: int) -> bytes:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(BytesIO(source))
    writer = PdfWriter()
    page = reader.pages[page_number - 1]
    # The standalone plate has no index page for a return link.
    page.pop("/Annots", None)
    writer.add_page(page)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()
