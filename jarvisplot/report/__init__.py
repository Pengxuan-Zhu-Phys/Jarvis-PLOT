"""Card-driven report components for Jarvis-PLOT.

Importing this package does not import the PDF renderer. Call
:func:`jarvisplot.report.api.build_report` or the ``jplot report`` verb
when a document should be measured or painted.
"""

from __future__ import annotations

__all__ = ["api"]


def __getattr__(name: str):
    if name == "api":
        from . import api

        return api
    raise AttributeError(name)
