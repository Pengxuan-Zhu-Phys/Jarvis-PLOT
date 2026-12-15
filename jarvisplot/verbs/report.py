"""Build, validate and inspect card-driven A4 reports.

The verb imports the report package only after the arguments parse, so
``jplot report -h`` does not load the PDF renderer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ..agent_io import EXIT_USAGE, envelope, error_payload, system_exit_code
from ..cli_help import RichArgumentParser

__all__ = ["build_parser", "run"]


class _UsageError(ValueError):
    pass


class _ReportParser(RichArgumentParser):
    def error(self, message: str) -> None:
        raise _UsageError(message)


def _parser(prog: str, **kwargs: Any) -> _ReportParser:
    parser = _ReportParser(prog=prog, add_help=False, **kwargs)
    parser.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    return parser


def _json_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="emit one JSON envelope (default when stdout is not a TTY)")
    parser.add_argument("--debug", action="store_true", help="show a traceback if publication fails unexpectedly")


def build_parser(prog: str = "jplot report") -> argparse.ArgumentParser:
    parser = _parser(
        prog,
        rich_title="report",
        description="Measure and paint an A4 report from JSON cards.",
        rich_usage=(
            f"{prog} build PATH [--out DIR] [--design|--both] [--json]\n"
            f"{prog} manual PATH [--out DIR] [--cid CID] [--json]\n"
            f"{prog} proof [--out DIR] [--frame PATH] [--json]\n"
            f"{prog} frame PATH [--out DIR] [--json]\n"
            f"{prog} validate PATH [--design|--both] [--json]\n"
            f"{prog} inspect PATH [--design|--both] [--json]\n"
            f"{prog} formats PATH [--json]"
        ),
    )
    _json_flags(parser)
    sub = parser.add_subparsers(dest="action", required=True, parser_class=_ReportParser)
    build = sub.add_parser(
        "build", help="write the report PDF and the body export",
        rich_title="report build",
        rich_usage=f"{prog} build PATH [--out DIR] [--design|--both] [--json]",
        add_help=False,
    )
    build.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    build.add_argument("path", type=Path, help="draft-3 report, or a draft-2 report")
    build.add_argument("--out", type=Path, default=Path("report-out"), help="output directory")
    build.add_argument("--design", action="store_true", help="write the design PDF instead of print")
    build.add_argument("--both", action="store_true", help="write print and design from the same plan")
    manual = sub.add_parser(
        "manual", help="write the component manual from the production engine",
        rich_title="report manual",
        rich_usage=f"{prog} manual PATH [--out DIR] [--cid CID] [--json]",
        add_help=False,
    )
    manual.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    manual.add_argument("path", type=Path, help="component manual specification")
    manual.add_argument("--out", type=Path, default=Path("report-out"), help="output directory")
    manual.add_argument("--cid", default=None, help="also write one comparison page for this CID")
    proof = sub.add_parser(
        "proof", help="compare the default and alternate page catalogs",
        rich_title="report proof",
        rich_usage=f"{prog} proof [--out DIR] [--frame PATH] [--json]",
        add_help=False,
    )
    proof.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    proof.add_argument("--out", type=Path, default=Path("report-out"), help="output directory")
    proof.add_argument("--frame", type=Path, default=None, help="A4 frame document")
    frame = sub.add_parser(
        "frame", help="paint a draft-1 frame or fixed-slot example",
        rich_title="report frame",
        rich_usage=f"{prog} frame PATH [--out DIR] [--json]",
        add_help=False,
    )
    frame.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    frame.add_argument("path", type=Path, help="draft-1 frame or fixed report")
    frame.add_argument("--out", type=Path, default=Path("report-out"), help="output directory")
    validate = sub.add_parser(
        "validate", help="load and measure a report without writing",
        rich_title="report validate",
        rich_usage=f"{prog} validate PATH [--design|--both] [--json]",
        add_help=False,
    )
    validate.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    validate.add_argument("path", type=Path, help="report document")
    validate.add_argument("--design", action="store_true", help="validate design guides instead of print")
    validate.add_argument("--both", action="store_true", help="validate print and design together")
    inspect = sub.add_parser(
        "inspect", help="show resolved placement, formats and page addresses",
        rich_title="report inspect",
        rich_usage=f"{prog} inspect PATH [--design|--both] [--json]",
        add_help=False,
    )
    inspect.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    inspect.add_argument("path", type=Path, help="report document")
    inspect.add_argument("--design", action="store_true", help="inspect design guides instead of print")
    inspect.add_argument("--both", action="store_true", help="inspect print and design together")
    formats = sub.add_parser(
        "formats", help="show the resolved format of each component",
        rich_title="report formats",
        rich_usage=f"{prog} formats PATH [--json]",
        add_help=False,
    )
    formats.add_argument("-h", "--help", action="help", help="Show this message and exit.")
    formats.add_argument("path", type=Path, help="report document")
    for child in (build, manual, proof, frame, validate, inspect, formats):
        _json_flags(child)
    return parser


def run(argv: Sequence[str], *, prog: str = "jplot report") -> int:
    tokens = list(argv)
    as_json = "--json" in tokens or not sys.stdout.isatty()
    parser = build_parser(prog)
    try:
        args = parser.parse_args(tokens)
    except _UsageError as exc:
        env = envelope("report", False, error=error_payload("UsageError", str(exc)))
        if as_json:
            return _emit(env, "report", EXIT_USAGE)
        sys.stderr.write(parser.format_help())
        sys.stderr.write(f"{prog}: error: {exc}\n")
        return EXIT_USAGE
    except SystemExit as exc:
        return system_exit_code(exc)

    from ..report.diagnostics import ReportFailure

    command = f"report {args.action}"
    try:
        data = _dispatch(args)
    except ReportFailure as exc:
        error = error_payload("ReportFailure", exc.diagnostics[0].message)
        error["hint"] = "The previous output was left unchanged."
        env = envelope(command, False, diagnostics=exc.to_list(), error=error)
        if as_json:
            return _emit(env, command, EXIT_USAGE)
        _panel(exc.diagnostics[0].message, exc.diagnostics)
        return EXIT_USAGE
    except Exception as exc:
        if args.debug:
            raise
        env = envelope(command, False, error=exc)
        if as_json:
            return _emit(env, command, 1)
        _panel(str(exc) or type(exc).__name__, ())
        return 1
    env = envelope(command, True, data=data)
    if as_json:
        return _emit(env, command, 0)
    _human(command, data)
    return 0


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    from ..report.api import (
        build_frame,
        build_manual,
        build_proof,
        build_report,
        inspect_report,
        validate_report,
    )

    action = args.action
    if action == "build":
        return build_report(args.path, args.out, design=args.design, both=args.both)
    if action == "manual":
        return build_manual(args.path, args.out, cid=args.cid)
    if action == "proof":
        return build_proof(args.out, args.frame)
    if action == "frame":
        return build_frame(args.path, args.out)
    if action == "validate":
        return validate_report(args.path, design=args.design, both=args.both)
    if action == "formats":
        inspected = inspect_report(args.path)
        return {
            "report_id": inspected["report_id"],
            "blocks": [
                {"cid": item["cid"], "type": item["type"], "format_id": item["format_id"], "format_digest": item["format_digest"], "origin": item["origin"]}
                for item in inspected["blocks"]
            ],
            "page": inspected["page"],
        }
    return inspect_report(args.path, design=args.design, both=args.both)


def _emit(env: dict[str, Any], command: str, code: int) -> int:
    payload = {
        "api_version": env["api_version"],
        "kind": env["kind"],
        "ok": env["ok"],
        "command": command,
        "data": env["data"],
        "diagnostics": env["diagnostics"],
        "error": env["error"],
    }
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, default=str)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return code


def _human(command: str, data: dict[str, Any]) -> None:
    sys.stdout.write(command + "\n")
    if data.get("report_id"):
        sys.stdout.write(f"report_id: {data['report_id']}\n")
    for name in data.get("outputs") or []:
        directory = data.get("directory")
        sys.stdout.write(f"{directory}/{name}\n" if directory else f"{name}\n")
    if "blocks" in data and "outputs" not in data:
        count = len(data["blocks"]) if isinstance(data["blocks"], list) else data["blocks"]
        sys.stdout.write(f"blocks: {count}\n")


def _panel(message: str, diagnostics) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    lines = [message]
    for item in diagnostics:
        if item.code:
            lines.append(f"{item.code}: {item.message}")
    console = Console(stderr=True, highlight=False)
    console.print(Panel(Text("\n".join(dict.fromkeys(lines)), style="red"), title="report", border_style="red"))
