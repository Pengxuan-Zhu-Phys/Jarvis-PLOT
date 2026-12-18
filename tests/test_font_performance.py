"""Operation-count checks for font caching.

These tests do not use wall-clock thresholds. Hashing and metadata parsing
must scale with unique faces, not with the number of identical text artists.
"""

from __future__ import annotations

from matplotlib import pyplot as plt

from jarvisplot.font_runtime import pin_figure_fonts
from jarvisplot.fontsys import faces
from jarvisplot.fontsys.resolver import clear_resolution_cache, resolve_font
from jarvisplot.fontsys.stats import reset_stats, snapshot


def _cold():
    faces._SHA.clear()
    faces._META.clear()
    faces._CMAP.clear()
    clear_resolution_cache()
    reset_stats()


def _pin(count: int, family: str = "DejaVu Sans"):
    figure = plt.figure()
    axis = figure.add_subplot(111)
    for _ in range(count):
        axis.text(0.2, 0.2, "Sample", fontfamily=family, fontweight="regular")
    pin_figure_fonts(figure)
    plt.close(figure)


def test_identical_artists_do_not_rehash_one_face():
    _cold()
    _pin(50)
    small = snapshot()
    _cold()
    _pin(500)
    large = snapshot()
    assert small["sha256_count"] >= 1
    assert large["sha256_count"] == small["sha256_count"]
    assert large["sha256_count"] < 50
    assert large["metadata_parse_count"] == small["metadata_parse_count"]
    assert large["bytes_hashed"] == small["bytes_hashed"]
    _cold()
    _pin(10)
    reset_stats()
    _pin(10)
    warm = snapshot()
    assert warm["sha256_count"] == 0
    assert warm["metadata_parse_count"] == 0


def test_warm_resolution_does_not_reread_registry_or_bytes():
    _cold()
    resolve_font("DejaVu Sans", weight="regular", style="normal")
    reset_stats()
    for _ in range(100):
        found = resolve_font("DejaVu Sans", weight="regular", style="normal")
    assert found["status"] == "EXACT"
    warm = snapshot()
    assert warm["sha256_count"] == 0
    assert warm["metadata_parse_count"] == 0
    assert warm["registry_read_count"] == 0
    assert warm["font_resolution_count"] == 100
