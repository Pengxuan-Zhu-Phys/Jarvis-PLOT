"""Structured report diagnostics.

A failed build raises :class:`ReportFailure` and does not replace the
previous output. Each diagnostic names the code, the document, and the
offending value.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Diagnostic:
    """One machine-readable report failure."""

    code: str
    message: str
    report_id: str | None = None
    cid: str | None = None
    format_id: str | None = None
    source: str | None = None
    pointer: str | None = None
    expected: Any = None
    actual: Any = None
    unit: str | None = None
    scope: str | None = None
    sheet: int | None = None
    target: str | None = None
    role: str | None = None
    peer: str | None = None
    card_pointer: str | None = None
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {key: value for key, value in asdict(self).items() if value is not None}
        if self.code == "REPORT_FIGURE_SPAN" and self.unit == "pt":
            payload["expected_width_pt"] = self.expected
            payload["actual_width_pt"] = self.actual
        return payload


class ReportFailure(Exception):
    """One or more diagnostics. The caller must not publish output."""

    def __init__(self, diagnostics: tuple[Diagnostic, ...] | list[Diagnostic]):
        items = tuple(diagnostics)
        if not items:
            items = (Diagnostic("REPORT_OUTPUT", "The report build failed."),)
        self.diagnostics = items
        super().__init__(items[0].message)

    def to_list(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.diagnostics]


def fail(diagnostic: Diagnostic) -> None:
    raise ReportFailure((diagnostic,))
