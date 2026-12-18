"""Place native Matplotlib artists in the same point boxes used by the report."""

from matplotlib.offsetbox import OffsetBox, TextArea
from matplotlib.transforms import (
    Bbox,
    BboxTransformTo,
    TransformedBbox,
)


def viewport(figure, box, canvas):
    """A live transform from unit coordinates to a top-left card allocation."""
    bounds = Bbox.from_bounds(
        box.x / canvas.w, 1 - box.bottom / canvas.h, box.w / canvas.w, box.h / canvas.h
    )
    return BboxTransformTo(TransformedBbox(bounds, figure.transFigure))


def _use_shared_font(settings: dict) -> None:
    """Turn @alias into the selected family before Matplotlib stores the string."""
    family = settings.get("fontfamily")
    if not isinstance(family, str):
        return
    from ...fonts import alias_of, resolve_font

    if alias_of(family) is None:
        return
    found = resolve_font(family, settings.get("fontweight", "normal"), settings.get("fontstyle", "normal"))
    settings["fontfamily"] = found["family"]


def place_text(artist, component, canvas, axis=None):
    box = component["box"]
    settings = dict(component["spec"].get("settings", {}))
    _use_shared_font(settings)
    ha = settings.pop("ha", "center")
    va = settings.pop("va", "center")
    left = box.x + settings.pop("pad_left", 0)
    right = box.right - settings.pop("pad_right", 0)
    top = box.y + settings.pop("pad_top", 0)
    bottom = box.bottom - settings.pop("pad_bottom", 0)
    x = {"left": left, "center": (left + right) / 2, "right": right}[ha]
    y = {"top": top, "center": (top + bottom) / 2, "bottom": bottom}[va]
    artist.set(ha=ha, va=va, **settings)
    position = x / canvas.w, 1 - y / canvas.h
    if axis is not None:
        axis.set_label_coords(*position, transform=artist.figure.transFigure)
    else:
        artist.set_transform(artist.figure.transFigure)
        artist.set_position(position)


def place_brand(fig, layout):
    if "axlogo" not in fig.axes:
        return
    credit = layout["CR01"]
    box = credit["box"]
    cfg = credit["spec"].get("settings", {})
    canvas = layout["FG01"]["box"]
    lines = cfg.get("lines", [])
    ha = cfg.get("ha", "left")
    left = box.x + cfg.get("pad_left", 0)
    right = box.right - cfg.get("pad_right", 0)
    x = {"left": left, "center": (left + right) / 2, "right": right}[ha]
    for index, artist in enumerate(fig.axes["axlogo"].texts):
        line = lines[index] if index < len(lines) else {}
        edge = line.get("ink_align")
        artist.set_horizontalalignment(ha)
        if edge:
            y = box.y if edge == "top" else box.bottom
            artist.set_verticalalignment(edge)
        else:
            y = box.y + (1 - artist.get_position()[1]) * box.h
        artist.set_transform(fig.fig.transFigure)
        artist.set_position((x / canvas.w, 1 - y / canvas.h))


def place_data(ax, layout, slot):
    """Keep the panel frame fixed when its data viewport is inset."""
    panel = layout[slot["spec"]["parent"]]["box"]
    data = slot["box"]
    if data == panel:
        return
    target = viewport(ax.figure, data, layout["FG01"]["box"])
    transform = ax.transScale + ax.transLimits + target
    clip = TransformedBbox(Bbox.unit(), target)
    for artist in [*ax.lines, *ax.collections, *ax.patches, *ax.images]:
        if (
            hasattr(artist, "get_offset_transform")
            and artist.get_offset_transform() == ax.transData
        ):
            artist.set_offset_transform(transform)
        elif artist.get_transform() == ax.transData or (
            hasattr(artist, "get_data_transform")
            and artist.get_data_transform() == ax.transData
        ):
            artist.set_transform(transform)
        else:
            continue
        if artist.get_clip_on():
            artist.set_clip_box(clip)


class ComponentLegendBox(OffsetBox):
    """Pack the legend's native DrawingArea and TextArea artists by CID."""

    def __init__(self, legend, layout):
        super().__init__()
        self.canvas = layout["FG01"]["box"]
        self.group = layout["LG01"]["box"]
        native = {}
        indices = {text: i for i, text in enumerate(legend.get_texts(), 1)}
        for column in legend._legend_handle_box.get_children():
            for entry in column.get_children():
                symbol, label = entry.get_children()
                if isinstance(symbol, TextArea):
                    symbol, label = label, symbol
                text = label.get_children()[0]
                index = indices[text]
                native[f"LS{index:02d}"] = symbol
                native[f"LT{index:02d}"] = label
        self.slots = {}
        for cid, slot in layout.items():
            spec = slot["spec"]
            if spec["kind"] == "LegendGroupTitle":
                native[cid] = TextArea(spec["text"])
            if cid in native:
                child = self.slots[cid] = native[cid]
                if isinstance(child, TextArea):
                    settings = dict(spec.get("settings") or {})
                    _use_shared_font(settings)
                    child.get_children()[0].set(**settings)
                self._children.append(child)
        self.set_figure(legend.figure)
        self.layout = layout
        # Bbox exports translate the canvas origin, including the native axes.
        self.set_offset(self._canvas_origin)

    def _canvas_origin(self, *args):
        return self.get_figure().transFigure.transform((0, 0))

    def artist_groups(self):
        """Expose the same artists to the detailed design overlay."""
        groups = {}
        for cid, child in self.slots.items():
            artist = child.get_children()[0] if isinstance(child, TextArea) else child
            while cid != "LG01":
                groups.setdefault(cid, []).append(artist)
                cid = self.layout[cid]["spec"]["parent"]
        return groups.items()

    def _get_bbox_and_child_offsets(self, renderer):
        scale = renderer.points_to_pixels(1)
        g = self.group
        bounds = Bbox.from_bounds(
            g.x * scale, (self.canvas.h - g.bottom) * scale, g.w * scale, g.h * scale
        )
        offsets = []
        for cid, child in self.slots.items():
            if not child.get_visible():
                continue
            slot = self.layout[cid]
            box = slot["box"]
            ha, va = "center", "center"
            b = child.get_bbox(renderer)
            if isinstance(child, TextArea):
                # TextArea adds baseline space for the font sample "lp". Center
                # the actual text bounds, independent of the previous draw/DPI.
                settings = slot["spec"]["settings"]
                ha, va = settings["ha"], settings["va"]
                x, y = child.get_offset()
                b = (
                    child.get_children()[0]
                    .get_window_extent(renderer)
                    .translated(-x, -y)
                )
            dx = {"left": 0, "center": 0.5, "right": 1}[ha]
            dy = {"bottom": 0, "center": 0.5, "top": 1}[va]
            offsets.append(
                (
                    box.x * scale - b.x0 + dx * (box.w * scale - b.width),
                    (self.canvas.h - box.bottom) * scale
                    - b.y0
                    + dy * (box.h * scale - b.height),
                )
            )
        return bounds, offsets


def place_axis_components(fig, name, plan):
    """Place panel and colorbar artists against their common figure grid."""
    layout = plan["components"]
    ax = getattr(fig.axes[name], "ax", fig.axes[name])
    canvas = layout["FG01"]["box"]
    for slot in layout.values():
        spec = slot["spec"]
        kind = spec.get("kind")
        if kind == "MainData" and spec["parent"] == plan["axes"][name]["cid"]:
            place_data(ax, layout, slot)
        owner = spec.get("axis")
        if owner != name:
            # YAML may put the shared title on the main panel instead.
            if kind in ("XTitle", "YTitle"):
                dim = kind[0].lower()
                if plan["axes"][owner].get("share_" + dim) == name:
                    axis = getattr(ax, dim + "axis")
                    outer = getattr(fig.axes[owner].ax, dim + "axis")
                    if axis.label.get_text() and not outer.label.get_text():
                        place_text(axis.label, slot, canvas, axis)
            continue
        if kind == "Title":
            title = fig._axis_headings.get(name, {}).get("title")
            if title is not None:
                place_text(title, slot, canvas)
        elif kind in ("XTitle", "YTitle"):
            axis = ax.xaxis if kind == "XTitle" else ax.yaxis
            if axis.label.get_text():
                place_text(axis.label, slot, canvas, axis)
    legend = ax.get_legend()
    component = plan["legend_components"].get(name)
    if component is None:
        return
    # Refresh only dynamic slots when a figure is rendered again.
    dynamic = plan.setdefault("legend_ids", {})
    for cid in dynamic.pop(name, ()):
        layout.pop(cid, None)
    if legend is None or not legend.get_visible() or not legend.get_texts():
        return
    records = component.resolve(
        plan, len(legend.get_texts()), legend.get_title().get_text()
    )
    layout.update(records)
    dynamic[name] = tuple(records)
    box = layout["LG01"]["box"]
    legend.set_bbox_to_anchor((0, 0, 1, 1), transform=viewport(fig.fig, box, canvas))
    legend._legend_box = ComponentLegendBox(legend, layout)
