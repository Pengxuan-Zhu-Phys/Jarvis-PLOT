from __future__ import annotations

import sys
import os
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvisplot.inner_func import clear_external_funcs


def pytest_configure(config):
    """Keep generated test figures and web exports with the Forge step."""
    if os.environ.get("JFORGE_STEP_DIR") and not config.option.basetemp:
        config.option.basetemp = str(Path(os.environ["JFORGE_STEP_DIR"]) / "pytest")


@pytest.fixture(autouse=True)
def _isolate_plot_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path / "jarvis-home"))


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _clear_external_funcs():
    clear_external_funcs()
    yield
    clear_external_funcs()
