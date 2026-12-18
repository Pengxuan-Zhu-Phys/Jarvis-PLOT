"""Text artists for axis-aligned titles and subtitles."""
import json
from functools import lru_cache
from pathlib import Path

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.cbook import normalize_kwargs
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation


@lru_cache(maxsize=1)
def _defaults():
    path = Path(__file__).resolve().parents[1] / "cards/default/axis_titles.json"
    return json.loads(path.read_text(encoding="utf-8"))


def axis_heading_text(fig, ax, config, field):
    """Build one Text artist; explicit geometry opts it out of auto placement."""
    card = _defaults()
    style = card[f"{field}_params"]
    params = normalize_kwargs(config.get(f"{field}_params") or {}, Text)
    preset = params.pop("position", style["position"])
    manual = bool({"x", "y", "horizontalalignment", "verticalalignment", "transform"} & params.keys())
    if isinstance(preset, str):
        preset = preset.strip().lower()
    if isinstance(preset, (list, tuple)):
        params["x"], params["y"] = preset
        preset, manual = style["position"], True
    if preset not in card["positions"]:
        if fig.logger:
            fig.logger.warning(f"Unknown {field} position {preset!r}; using {style['position']!r}.")
        preset = style["position"]

    opts = normalize_kwargs(card["positions"][preset], Text)
    opts.update({k: v for k, v in style.items() if k != "position"})
    if "fontproperties" in params:
        opts.pop("fontsize", None)
    opts.update(params)
    coords = opts.pop("transform", "axes")
    transforms = {"axes": ax.transAxes, "data": ax.transData, "figure": fig.fig.transFigure,
                  True: ax.transAxes, False: ax.transData}
    opts["transform"] = transforms.get(coords, coords) if isinstance(coords, (str, bool)) else coords
    opts.pop("s", None)
    return ax.text(s=str(config[field]), **opts), manual


def fit_axis_headings(fig):
    """Align baselines and stack colliding headings above their panel."""
    if not fig._axis_headings:
        return
    # Tick measurement must use the extracted face. A raw Helvetica collection
    # fails to load glyphs at the small sizes used on paper cards.
    from ..font_runtime import pin_figure_fonts
    pin_figure_fonts(fig.fig)
    canvas = fig.fig
    renderer = RendererAgg(1, 1, canvas.dpi)
    defaults = _defaults()
    gap = renderer.points_to_pixels(defaults["gap_pt"])
    axis_pad = renderer.points_to_pixels(defaults["axis_pad_pt"])
    for name, headings in fig._axis_headings.items():
        ax = fig.axes[name]
        headings = {key: text for key, text in headings.items() if text.get_visible()}
        if not headings:
            continue
        boxes = {}
        for field, text in headings.items():
            text.set_transform(ax.transAxes)
            text.set_va("baseline")
            boxes[field] = text.get_window_extent(renderer)
        # Leave space for descenders in both labels at the shared baseline.
        lift = ax.bbox.ymax + axis_pad - min(box.ymin for box in boxes.values())
        offsets = dict.fromkeys(headings, lift)
        if "title" in headings and "subtitle" in headings:
            title, sub = boxes["title"], boxes["subtitle"]
            if title.xmin < sub.xmax + gap and sub.xmin < title.xmax + gap:
                offsets["title"] += sub.ymax - title.ymin + gap
        for field, text in headings.items():
            offset = ScaledTranslation(0, offsets[field] / canvas.dpi, canvas.dpi_scale_trans)
            text.set_transform(ax.transAxes + offset)

        # A paper card has a fixed canvas. Make room for the second row by
        # shortening the panel and its aligned colorbar, keeping their bases.
        ceiling = canvas.bbox.ymax
        for other in fig.axes.values():
            # A horizontal colorbar or an upper ratio panel owns its space.
            rect = other.bbox
            if rect.ymin >= ax.bbox.ymax and rect.xmin < ax.bbox.xmax and ax.bbox.xmin < rect.xmax:
                bounds = other.get_tightbbox(renderer)
                if bounds is not None:
                    ceiling = min(ceiling, bounds.ymin)
        legend = ax.get_legend()
        if legend is not None:
            bounds = legend.get_window_extent(renderer)
            if bounds.ymin >= ax.bbox.ymax:
                ceiling = min(ceiling, bounds.ymin)
        overflow = max(text.get_window_extent(renderer).ymax for text in headings.values()) + gap - ceiling
        if overflow <= 0:
            continue
        panel = ax.get_position()
        scale = 1 - overflow / ax.bbox.height
        if scale <= 0:
            raise ValueError(f"Headings for {name!r} exceed the available panel height.")
        for other_name, other in fig.axes.items():
            if other_name == "axlogo":
                continue
            rect = other.get_position()
            if panel.ymin - 1e-8 <= rect.ymin and rect.ymax <= panel.ymax + 1e-8:
                bottom = panel.ymin + (rect.ymin - panel.ymin) * scale
                other.set_position([rect.xmin, bottom, rect.width, rect.height * scale])
