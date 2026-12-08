"""Renderer-dependent geometry for classic flowchart variable inputs."""

import numpy as np
from matplotlib.artist import Artist


class VariablePort(Artist):
    # Position the marker and attached lines before the Axes paints either.
    zorder = -1

    def __init__(self, label, marker):
        super().__init__()
        self.label = label
        self.marker = marker
        self.incoming_lines = []

    def draw(self, renderer):
        text_left = self.label.get_window_extent(renderer).x0
        radius_pt = (self.marker.get_markersize() + self.marker.get_markeredgewidth()) / 2
        center_px = text_left - renderer.points_to_pixels(5.0 + radius_pt)
        center_x = self.axes.transData.inverted().transform((center_px, 0))[0]
        self.marker.set_xdata([center_x])
        for line in self.incoming_lines:
            xs = line.get_xdata()
            line.set_xdata(np.linspace(xs[0], center_x, len(xs)))
        self.stale = False
