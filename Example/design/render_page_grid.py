"""A4 design-reference sheet for the paper column grid.

Visual language matches the JarvisPLOT design-reference plates: pale field,
yellow figure faces, pink margin rules, blue dimension lines, the Jarvis-HEP
mark. The twelve columns are a vertical line grid across the whole content
box, closed at the bottom by a blueprint dimension chain.

  margin 20 mm, column 13.25 mm, sep 1 mm
  12 × 13.25 + 11 × 1 = 170 mm content width

The yellow sheets are the shipped a4paper card figsizes, read from the
card JSON. A standard ratio set has not been designed, so the cards are
not resized onto the column grid. The sheet covers the grid and leaves
the lines visible at half strength.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from jarvisplot.Figure.design_grid import PAPER_COLUMN_MM, PAPER_GUTTER_MM


A4 = (210.0, 297.0)
MARGIN = 20.0
COLUMN = PAPER_COLUMN_MM
GUTTER = PAPER_GUTTER_MM
CONTENT_W = 12 * COLUMN + 11 * GUTTER
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGO = ROOT / "jarvisplot" / "cards" / "icons" / "JarvisHEP.png"
# (span label, card path, copies). None places as many as fit in the content width.
DRAW = (
    ("2×1", "jarvisplot/cards/a4paper/2x1/rect.json", 2),
    ("2×1", "jarvisplot/cards/a4paper/2x1/rectratio.json", 2),
    ("4×1", "jarvisplot/cards/a4paper/4x1/rect_cmap.json", None),
)

FACE = "#FFEC73"
FIELD = "#FFF6D0"
DIM = "#1F21E9"
PINK = "#FF3FA4"
NAME = "#1A237E"
INK = "#111111"
RULE = "#C4B06A"
QUIET = "#6B6258"

def _cm(mm: float) -> str:
    return f"{mm / 10:.3f} cm"


def _num(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text if "." in text else text + ".0"


def _card(rel: str) -> dict:
    figsize = json.loads((ROOT / rel).read_text())["Frame"]["figure"]["figsize"]
    width_in, height_in = float(figsize[0]), float(figsize[1])
    return {
        "rel": rel,
        "stem": Path(rel).stem,
        "w_in": width_in,
        "h_in": height_in,
        "w": width_in * 25.4,
        "h": height_in * 25.4,
    }


def _inches(card: dict) -> str:
    return f"{_num(card['w_in'])} × {_num(card['h_in'])} in"


def _column_edges(origin: float) -> list[float]:
    edges = []
    x = origin
    for _ in range(12):
        edges.append(x)
        x += COLUMN
        edges.append(x)
        x += GUTTER
    return edges


def _column_spans(origin: float):
    spans = []
    x = origin
    for index in range(12):
        spans.append((x, x + COLUMN, "col", index + 1))
        x += COLUMN
        if index < 11:
            spans.append((x, x + GUTTER, "sep", index + 1))
            x += GUTTER
    return spans


def _knockout(face: str):
    return {"boxstyle": "square,pad=0.12", "fc": face, "ec": "none", "alpha": 1}


def _dim_v(ax, x, y0, y1, toward, tick=1.6):
    ax.plot([x, x], [y0, y1], color=DIM, lw=0.7, solid_capstyle="butt", zorder=8)
    ax.plot([x - tick / 2, x + tick / 2], [y0, y0], color=DIM, lw=0.7, zorder=8)
    ax.plot([x - tick / 2, x + tick / 2], [y1, y1], color=DIM, lw=0.7, zorder=8)
    end = x + toward * 4.4
    ax.plot([x, end], [y0, y0], color=DIM, lw=0.45, solid_capstyle="butt", zorder=8)
    ax.plot([x, end], [y1, y1], color=DIM, lw=0.45, solid_capstyle="butt", zorder=8)


def _height_block(ax, x, y, card, ha):
    ax.text(x, y + 2.6, f"{_num(card['h_in'])} in", ha=ha, va="bottom", fontsize=7, color=DIM,
            fontfamily="DejaVu Sans", fontweight="bold", zorder=9)
    ax.text(x, y - 1.4, _cm(card["h"]), ha=ha, va="top", fontsize=5.5, color=DIM,
            fontfamily="DejaVu Sans Mono", zorder=9)


def _badge(ax, logo, x, y, words):
    side = 4.4
    ax.imshow(logo, extent=(x, x + side, y, y + side), interpolation="hanning", zorder=7, aspect="auto")
    if not words:
        return
    ax.text(x + side + 0.7, y + side - 0.15, "Powered by", ha="left", va="top",
            fontsize=3.4, color=INK, fontfamily="DejaVu Sans", zorder=7)
    ax.text(x + side + 0.7, y + 0.15, "Jarvis-HEP", ha="left", va="bottom",
            fontsize=5, color=INK, fontfamily="DejaVu Sans", fontweight="bold", zorder=7)


def _tile(ax, logo, x, y, card, title):
    width, height = card["w"], card["h"]
    ax.add_patch(Rectangle((x, y), width, height, facecolor=FACE, edgecolor="none", zorder=4))
    ax.plot([x, x + width], [y, y + height], color=RULE, lw=0.4, solid_capstyle="butt", zorder=4.2)
    ax.plot([x, x + width], [y + height, y], color=RULE, lw=0.4, solid_capstyle="butt", zorder=4.2)
    plate = _knockout(FACE)
    cx = x + width / 2
    cy = y + height / 2 + (1.6 if height >= 58 else 0)
    lines = (
        (title, 8, NAME, "DejaVu Sans", "bold"),
        (card["stem"], 6.5, NAME, "DejaVu Sans", "bold"),
        (_inches(card), 6, INK, "DejaVu Sans", "normal"),
        (f"{_cm(width)} × {_cm(height)}", 5, INK, "DejaVu Sans Mono", "normal"),
    )
    step = 4.3
    origin = cy + step * (len(lines) - 1) / 2
    for index, (text, size, color, family, weight) in enumerate(lines):
        ax.text(
            cx, origin - index * step, text,
            ha="center", va="center", fontsize=size, color=color, fontfamily=family,
            fontweight=weight, zorder=6.5, bbox=plate,
        )
    if height >= 46:
        _badge(ax, logo, x + 1.6, y + 1.6, words=width >= 70)


def _pink(ax, x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], color=PINK, lw=0.55, solid_capstyle="butt", zorder=3)


def render(path: Path) -> None:
    page_w, page_h = A4
    logo = plt.imread(LOGO)
    figure = plt.figure(figsize=(page_w / 25.4, page_h / 25.4), dpi=200, facecolor="white")
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_axis_off()
    ax.set_aspect("equal")

    left = MARGIN
    right = MARGIN + CONTENT_W
    bottom = MARGIN
    top = page_h - MARGIN

    ax.add_patch(Rectangle((0, 0), page_w, page_h, facecolor="white", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((left, bottom), CONTENT_W, top - bottom, facecolor=FIELD, edgecolor="none", zorder=1))

    _pink(ax, 0, top, page_w, top)
    _pink(ax, 0, bottom, page_w, bottom)
    _pink(ax, left, 0, left, page_h)
    _pink(ax, right, 0, right, page_h)

    # The grid is drawn first. Each yellow sheet then covers it, and a lighter
    # copy of the same lines is drawn back on top of the sheet.
    edges = _column_edges(left)
    spans = _column_spans(left)
    chain_y = bottom + 11.0
    overall_y = bottom + 4.2
    for x in edges:
        ax.plot(
            [x, x], [overall_y - 1.6, top + 2.4],
            color=DIM, lw=0.45, solid_capstyle="butt", zorder=3.2,
        )

    cursor = top
    placed = []
    tiles = []
    for index, (title, rel, copies) in enumerate(DRAW):
        card = _card(rel)
        fit = 1
        while (fit + 1) * card["w"] + fit * GUTTER <= CONTENT_W + 0.05:
            fit += 1
        count = fit if copies is None else min(copies, fit)
        y = cursor - card["h"]
        x = left
        for _ in range(count):
            _tile(ax, logo, x, y, card, title)
            tiles.append((x, y, card["w"], card["h"]))
            x += card["w"] + GUTTER
        row_end = left + count * card["w"] + (count - 1) * GUTTER
        _pink(ax, 0, y, page_w, y)
        placed.append((y, card, row_end, count, fit))
        cursor = y - GUTTER
        _pink(ax, 0, y - GUTTER, page_w, y - GUTTER)
        spare = right - row_end
        if spare > 8:
            ax.text(
                row_end + 2.2, y + card["h"] / 2,
                f"{count} fit in 17.000 cm\n"
                f"{fit + 1} cards are {_cm((fit + 1) * card['w'] + fit * GUTTER)}",
                ha="left", va="center", fontsize=5, color=INK, fontfamily="DejaVu Sans", zorder=6.5,
                bbox=_knockout(FIELD),
            )
        elif spare > 0.4 and index == 0:
            ax.text(
                page_w - 1.6, y + card["h"] / 2, f"{_cm(spare)}\nshort",
                ha="right", va="center", fontsize=5.5, color=DIM, fontfamily="DejaVu Sans Mono", zorder=9,
            )

    for x, y, width, height in tiles:
        for edge in edges:
            if x + 0.05 < edge < x + width - 0.05:
                ax.plot(
                    [edge, edge], [y, y + height],
                    color=DIM, lw=0.45, alpha=0.45, solid_capstyle="butt", zorder=4.6,
                )
        ax.add_patch(Rectangle(
            (x, y), width, height, fill=False, edgecolor=INK, linewidth=0.7,
            joinstyle="miter", zorder=5.9,
        ))
    for x0, x1, kind, index in spans:
        if kind != "col":
            continue
        ax.text(
            (x0 + x1) / 2, top - 3.4, str(index),
            ha="center", va="center", fontsize=6, color=DIM, fontfamily="DejaVu Sans",
            fontweight="bold", zorder=6.5, bbox=_knockout(FACE),
        )

    # Row sep, same 1 mm. Keep the label clear of the height dimension at this corner.
    seam = placed[0][0] - GUTTER / 2
    ax.plot([1.6, left - 7.4], [seam, seam], color=DIM, lw=0.55, solid_capstyle="butt", zorder=8)
    ax.text(
        1.6, seam - 2.6, f"sep {_cm(GUTTER)}",
        ha="left", va="top", fontsize=5, color=DIM, fontfamily="DejaVu Sans Mono", zorder=9,
        bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.92},
    )

    for index, (row_y, card, _row_end, _count, _fit) in enumerate(placed):
        if index != 1:
            _dim_v(ax, left - 5.6, row_y + 1.2, row_y + card["h"] - 1.2, toward=1)
            _height_block(ax, 1.6, row_y + card["h"] / 2, card, "left")
        else:
            _dim_v(ax, right + 5.6, row_y + 1.2, row_y + card["h"] - 1.2, toward=-1)
            _height_block(ax, page_w - 1.6, row_y + card["h"] / 2, card, "right")

    # Canvases that share a figsize, or that are too tall to draw under the rows.
    band_top = placed[-1][0] - GUTTER
    field = _knockout(FIELD)
    full = _card("jarvisplot/cards/a4paper/1x1/ternary.json")
    marginal = _card("jarvisplot/cards/a4paper/2x1/rect_marginal.json")
    tall = _card("jarvisplot/cards/a4paper/2x1/rect5x1.json")
    dynesty = _card("jarvisplot/cards/a4paper/2x1/dynesty_runplot.json")
    tall_name = "2×1 rect5x1, dynesty" if (tall["w"], tall["h"]) == (dynesty["w"], dynesty["h"]) else "2×1 rect5x1"
    quarter = _card("jarvisplot/cards/a4paper/4x1/rect.json")
    notes = (
        f"1×1 ternary   {_inches(full)}   =   {_cm(full['w'])} × {_cm(full['h'])}",
        f"2×1 rect_marginal   {_inches(marginal)}   =   {_cm(marginal['w'])} × {_cm(marginal['h'])}",
        f"{tall_name}   {_inches(tall)}   =   {_cm(tall['w'])} × {_cm(tall['h'])}",
        f"4×1 rect, ternary, ternary_cmap   {_inches(quarter)}   same canvas as 2×1 rect",
    )
    for index, note in enumerate(notes):
        ax.text(
            left + 1.6, band_top - 3.2 - index * 4.3, note,
            ha="left", va="top", fontsize=5.5, color=INK, fontfamily="DejaVu Sans",
            zorder=6.5, bbox=field,
        )

    # Blueprint chain: every column and every sep, then the overall width outside it.
    ax.plot([edges[0], edges[-1]], [chain_y, chain_y], color=DIM, lw=0.7, solid_capstyle="butt", zorder=8)
    for x in edges:
        ax.plot([x, x], [chain_y - 1.15, chain_y + 1.15], color=DIM, lw=0.7, solid_capstyle="butt", zorder=8)
    for x0, x1, kind, _index in spans:
        number = f"{(COLUMN if kind == 'col' else GUTTER) / 10:.3f}"
        ax.text(
            (x0 + x1) / 2, chain_y + 1.45, number,
            ha="center", va="bottom", fontsize=4.4, color=DIM, fontfamily="DejaVu Sans Mono",
            zorder=9, bbox={"boxstyle": "square,pad=0.02", "fc": FIELD, "ec": "none"},
        )
    ax.text(
        left - 1.3, chain_y + 1.45, "cm",
        ha="right", va="bottom", fontsize=4.4, color=DIM, fontfamily="DejaVu Sans Mono", zorder=9,
    )
    ax.plot(
        [edges[0], edges[-1]], [overall_y, overall_y],
        color=DIM, lw=0.7, solid_capstyle="butt", zorder=8,
    )
    for x in (edges[0], edges[-1]):
        ax.plot([x, x], [overall_y - 1.3, overall_y + 1.3], color=DIM, lw=0.7, zorder=8)
    ax.text(
        (edges[0] + edges[-1]) / 2, overall_y + 1.2, _cm(CONTENT_W),
        ha="center", va="bottom", fontsize=6, color=DIM, fontfamily="DejaVu Sans Mono",
        zorder=9, bbox=_knockout(FIELD),
    )


    # Header sits in the top margin, aligned to the content edge.
    mark = 12.0
    ax.imshow(
        logo, extent=(left, left + mark, top + 4.0, top + 4.0 + mark),
        interpolation="hanning", zorder=7, aspect="auto",
    )
    ax.text(
        left + mark + 2.4, top + 12.2, "JarvisPLOT design reference",
        ha="left", va="center", fontsize=13, color=NAME, fontfamily="DejaVu Sans",
        fontweight="bold", zorder=7,
    )
    ax.text(
        left + mark + 2.4, top + 6.6, "A4Paper bundles",
        ha="left", va="center", fontsize=8.5, color=PINK, fontfamily="DejaVu Sans",
        fontstyle="italic", zorder=7,
    )
    ax.text(
        right + 1.6, top + 11.4, "2 cm margins",
        ha="left", va="center", fontsize=7.5, color=PINK, fontfamily="DejaVu Sans", zorder=7,
    )
    ax.text(
        right + 1.6, top + 7.2, _cm(MARGIN),
        ha="left", va="center", fontsize=5.5, color=PINK, fontfamily="DejaVu Sans Mono", zorder=7,
    )

    ax.text(
        left, 11.2,
        f"A4 {_cm(page_w)} × {_cm(page_h)}.   "
        f"Column {_cm(COLUMN)}.   Sep {_cm(GUTTER)}.   "
        "Yellow sheets are the a4paper card figsize.",
        ha="left", va="center", fontsize=5.5, color=QUIET, fontfamily="DejaVu Sans", zorder=7,
    )
    ax.text(
        left, 6.2,
        "Standard size ratios are not set. The cards are not resized onto this column grid.",
        ha="left", va="center", fontsize=5.5, color=QUIET, fontfamily="DejaVu Sans", zorder=7,
    )

    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=200)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    render(HERE / "a4-page-grid.png")
