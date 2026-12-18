"""Discover fonts and maintain the default typography card for agents and humans."""

from __future__ import annotations

import argparse
import json
import sys
from io import StringIO
from typing import Any, Sequence

from ..agent_io import EXIT_USAGE, emit, envelope, error_payload, exit_code_for, system_exit_code
from ..cli_help import RichArgumentParser, terminal_width

__all__ = ["build_parser", "run"]

ROLES = ("title", "axis_label", "tick", "legend", "text", "annotation", "caption")


class _UsageError(ValueError):
    pass


class _FontArgumentParser(RichArgumentParser):
    """Defer errors to run() so machine invocations never print human help."""

    def error(self, message: str) -> None:
        raise _UsageError(message)


def _json_option(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    parser.add_argument(
        "--json", action="store_true", default=False if root else argparse.SUPPRESS,
        help="emit one JSON envelope (default when stdout is not a TTY)",
    )


def build_parser(prog: str = "jplot fonts") -> argparse.ArgumentParser:
    parser = _FontArgumentParser(
        prog=prog, rich_title="fonts",
        description="Discover available fonts and edit the persistent default typography card.",
        rich_usage=(
            f"{prog} [--json]\n"
            f"{prog} show [ROLE] [--recommended] [--json]\n"
            f"{prog} list [--all] [--filter TEXT] [--used-by RENDERER] [--source SOURCE] [--refresh] [--json]\n"
            f"{prog} resolve FAMILY_OR_ALIAS [--weight WEIGHT] [--style STYLE] [--text TEXT] [--strict] [--json]\n"
            f"{prog} check [CARD] [--strict] [--used-by RENDERER] [--json]\n"
            f"{prog} install standard|FILE [--dry-run] [--json]\n"
            f"{prog} remove FACE_ID [--dry-run] [--yes] [--json]\n"
            f"{prog} set PATH VALUE [--json]\n"
            f"{prog} reset [PATH] [--json]"
        ),
    )
    _json_option(parser, root=True)
    sub = parser.add_subparsers(dest="action", parser_class=_FontArgumentParser)
    show = sub.add_parser(
        "show", help="show the effective or recommended card, optionally for one role",
        rich_title="fonts show", rich_usage=f"{prog} show [ROLE] [--recommended] [--json]",
    )
    show.add_argument("role", nargs="?", choices=ROLES, metavar="ROLE", help="title / axis_label / tick / legend / text / annotation / caption")
    show.add_argument("--recommended", action="store_true", help="read the bundled recommendation without user overrides")
    listing = sub.add_parser(
        "list", help="show shared aliases, or list discovered font faces",
        rich_title="fonts list",
        rich_usage=f"{prog} list [--all] [--filter TEXT] [--used-by RENDERER] [--source SOURCE] [--refresh] [--json]",
    )
    listing.add_argument("--all", action="store_true", help="list every discovered face instead of the alias overview")
    listing.add_argument("--filter", dest="query", metavar="TEXT", help="case-insensitive family or alias filter")
    listing.add_argument("--used-by", choices=("figure", "report", "flowchart"), help="keep aliases used by one renderer")
    listing.add_argument("--source", choices=("managed", "system", "bundled"), help="keep faces from one source")
    listing.add_argument("--refresh", action="store_true", help="rescan fonts in this process before listing")
    resolve = sub.add_parser(
        "resolve", help="resolve a family, filename, or @alias to the selected face",
        rich_title="fonts resolve",
        rich_usage=f"{prog} resolve FAMILY_OR_ALIAS [--weight WEIGHT] [--style STYLE] [--text TEXT] [--strict] [--json]",
    )
    resolve.add_argument("family", metavar="FAMILY_OR_ALIAS", help="a font family, a filename, or an alias such as @mono")
    resolve.add_argument("--weight", default="normal", help="font weight, e.g. normal, bold, or 600")
    resolve.add_argument("--style", default="normal", choices=("normal", "italic", "oblique"), help="font face style")
    resolve.add_argument("--text", default=None, help="check that the selected face can draw this text")
    resolve.add_argument("--strict", action="store_true", help="reject substitutions, missing weights, and missing glyphs")
    check = sub.add_parser(
        "check", help="validate the shared font card or a document card",
        rich_title="fonts check",
        rich_usage=f"{prog} check [CARD] [--strict] [--used-by RENDERER] [--json]",
    )
    check.add_argument("card", nargs="?", help="a report JSON card or figure YAML to inspect")
    check.add_argument("--strict", action="store_true", help="reject substitutions and incomplete faces")
    check.add_argument("--used-by", choices=("figure", "report", "flowchart"), help="check one renderer category")
    install = sub.add_parser(
        "install", help="install the standard redistributable fonts or one local font file",
        rich_title="fonts install",
        rich_usage=f"{prog} install standard|FILE [--dry-run] [--json]",
    )
    install.add_argument("target", metavar="TARGET", help="standard, or a path to a .ttf, .otf, or .ttc file")
    install.add_argument("--dry-run", action="store_true", help="show the plan without downloading or copying")
    remove = sub.add_parser(
        "remove", help="remove one Jarvis-managed face; system fonts are never deleted",
        rich_title="fonts remove",
        rich_usage=f"{prog} remove FACE_ID [--dry-run] [--yes] [--json]",
    )
    remove.add_argument("face_id", metavar="FACE_ID", help="sha256:<digest>:<index> from fonts list --source managed")
    remove.add_argument("--dry-run", action="store_true", help="show the face that would be removed")
    remove.add_argument("--yes", action="store_true", help="remove without an interactive confirmation")
    setting = sub.add_parser(
        "set", help="validate and persist one default card field",
        rich_title="fonts set", rich_usage=f"{prog} set PATH VALUE [--json]",
    )
    setting.add_argument("path", metavar="PATH", help="e.g. families.sans, math.fontset, or roles.title.size_pt")
    setting.add_argument("value", metavar="VALUE", help="a JSON scalar or plain string; null inherits the style card size")
    reset = sub.add_parser(
        "reset", help="restore a field or the whole card to bundled recommendations",
        rich_title="fonts reset", rich_usage=f"{prog} reset [PATH] [--json]",
    )
    reset.add_argument("path", nargs="?", metavar="PATH", help="one editable field; omit to remove all user overrides")
    for child in (show, listing, resolve, check, install, remove, setting, reset):
        _json_option(child)
    return parser


def _scalar(value: str) -> Any:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    if isinstance(parsed, (dict, list)):
        raise _UsageError("VALUE must be a JSON scalar or plain string, not an object or array")
    return parsed


def run(argv: Sequence[str], *, prog: str = "jplot fonts") -> int:
    tokens = list(argv)
    as_json = "--json" in tokens or not sys.stdout.isatty()
    parser = build_parser(prog)
    try:
        args = parser.parse_args(tokens)
    except _UsageError as exc:
        env = envelope("fonts", False, error=error_payload("UsageError", str(exc)))
        if as_json:
            return emit(env)
        sys.stderr.write(parser.format_help())
        sys.stderr.write(f"{prog}: error: {exc}\n")
        return EXIT_USAGE
    except SystemExit as exc:
        return system_exit_code(exc)
    except KeyboardInterrupt:
        return 130

    # Import only after argv is known to be valid; help does not load Matplotlib.
    from ..fonts import (
        FontCardUsageError, FontManager, check_fonts, font_card_payload, font_inventory,
        reset_font_card, resolve_font, update_font_card,
    )
    from ..fontsys.card import FontCardError
    from ..fontsys.registry import FontDataError
    from ..report.diagnostics import ReportFailure

    action = args.action or "show"
    kind = f"fonts.{action}"
    manager = FontManager()
    data: dict = {}
    try:
        if action == "show":
            data = font_card_payload(role=getattr(args, "role", None), recommended=getattr(args, "recommended", False))
        elif action == "list":
            data = font_inventory(
                query=args.query, refresh=args.refresh, source=args.source,
                used_by=args.used_by, all_faces=args.all,
            )
        elif action == "resolve":
            weight = _scalar(args.weight)
            data = resolve_font(args.family, weight=weight, style=args.style, text=args.text, strict=args.strict)
        elif action == "check":
            data = check_fonts(strict=args.strict, used_by=args.used_by) if not args.card else manager.check(
                strict=args.strict, used_by=args.used_by, document=args.card,
            )
        elif action == "install":
            if args.target == "standard":
                data = manager.install_standard(dry_run=args.dry_run)
            else:
                data = manager.install_file(args.target, dry_run=args.dry_run)
        elif action == "remove":
            data = manager.remove(args.face_id, dry_run=args.dry_run, yes=args.yes, interactive=sys.stdin.isatty())
        elif action == "set":
            data = update_font_card(args.path, _scalar(args.value))
        else:
            data = reset_font_card(args.path)
        diagnostics = data.get("diagnostics") if isinstance(data, dict) else None
        env = envelope(kind, bool(data.get("ok", True)), data=data, diagnostics=diagnostics)
    except (_UsageError, FontCardUsageError, FontCardError) as exc:
        env = envelope(kind, False, error=error_payload("UsageError", str(exc)))
        data = {}
    except FontDataError as exc:
        env = envelope(
            kind, False, diagnostics=exc.diagnostics, error=error_payload("FontDataError", str(exc)),
        )
        data = {}
    except ReportFailure as exc:
        data = {"ok": False, "document_error": True, "diagnostics": exc.to_list(), "results": []}
        env = envelope(
            kind, False, data=data, diagnostics=data["diagnostics"],
            error=error_payload("ReportFailure", str(exc)),
        )
    except (OSError, ValueError) as exc:
        env = envelope(kind, False, error=exc)
        data = {}
    except KeyboardInterrupt:
        return 130
    document_error = data.get("document_error") or any(
        item.get("code") in {"REPORT_SCHEMA", "REPORT_INVALID_FIELD"} for item in env["diagnostics"]
    )
    if document_error and not env.get("error"):
        env["error"] = error_payload("FontDocumentError", data.get("message") or "Invalid font document.")
    if env.get("error"):
        hint = next((item["hint"] for item in env["diagnostics"] if item.get("hint")), None)
        env["error"]["hint"] = hint or f"Check the input and run {prog} {action} --help."
    error_type = str((env.get("error") or {}).get("type") or "")
    usage = document_error or error_type in {"UsageError", "FontDataError", "ReportFailure", "ArgumentError"}
    if as_json:
        emit(env)
        return EXIT_USAGE if usage else exit_code_for(env)
    sys.stderr.write(_render_human(action, env, prog=prog))
    if usage:
        return EXIT_USAGE
    return exit_code_for(env)


def _size(value: Any) -> str:
    return "inherit" if value is None else f"{value:g} pt" if isinstance(value, (float, int)) else str(value)


def _family(role: dict, card: dict) -> str:
    family = role.get("family", "—")
    return str(card.get("families", {}).get(family, family))


def _render_human(action: str, env: dict, *, prog: str = "jplot fonts") -> str:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    is_tty = sys.stdout.isatty()
    console = Console(file=StringIO(), width=terminal_width(), force_terminal=is_tty,
                      color_system="standard" if is_tty else None, highlight=False)

    def panel(title: str, body: Any) -> None:
        console.print(Panel(body, title=Text(title, style="bold magenta"), title_align="left",
                            border_style="dim", width=console.width))

    if env.get("error"):
        panel(f"fonts {action} · failed", Text(f"{env['error']['type']}: {env['error']['message']}", style="red"))
        return console.file.getvalue()
    data = env["data"]
    if action in {"show", "set", "reset"}:
        card = data["card"]
        recommended = data["recommended"]
        label = "Recommended" if data.get("source") == "recommended" else "Default"
        intro = Text(f"{label} typography card\n", style="bold cyan")
        families = card["families"]
        intro.append(
            f"Sans: {families['sans']} · Serif: {families['serif']} · "
            f"Mono: {families.get('mono', '—')} · Body: {families.get('body', '—')}\n"
        )
        intro.append(f"User overrides: {data['user_path']}", style="dim")
        panel(f"fonts {action}", intro)
        table = Table(expand=True, box=box.SIMPLE, padding=(0, 1), show_edge=False)
        table.add_column("Role", style="bold cyan", width=11)
        table.add_column("Default", ratio=1, overflow="fold")
        table.add_column("Size", width=8)
        table.add_column("Recommended", ratio=1, overflow="fold")
        table.add_column("Face", ratio=1, overflow="fold")
        for name, role in data["roles"].items():
            rec = recommended["roles"][name]
            table.add_row(name, _family(role, card), _size(role.get("size_pt")),
                          f"{_family(rec, recommended)}\n{_size(rec.get('recommended_size_pt'))} reference",
                          f"{role.get('weight', 'normal')} / {role.get('style', 'normal')}")
        panel("Role defaults", table)
        notes = Text(f"MathText: {card['math']['fontset']} · Recommended: {recommended['math']['fontset']}\n")
        notes.append("Size inherit keeps the selected style card's size. Reference sizes help draft a new style.\n", style="dim")
        notes.append("Priority: explicit YAML/layer → explicit user role fields → style card → recommended card.\n")
        notes.append("$…$ formulas use MathText; external LaTeX has its own font configuration.", style="dim")
        notes.append("\nShared aliases: @sans @serif @mono @body @math. A component uses the alias; size and weight stay on the component.\n")
        notes.append("Helvetica substitutes the first available: Arial → Liberation Sans → Nimbus Sans → DejaVu Sans.\n")
        notes.append("Arial substitutes Liberation Sans at the same weight. Other explicit families do not substitute.\n")
        notes.append("Use fonts check to inspect the actual fonts selected.", style="dim")
        panel("Typography policy", notes)
        panel("Open next", Text(f"{prog} check\n{prog} set roles.title.size_pt 14\n{prog} reset roles.title.size_pt\njplot man fonts"))
    elif action == "list" and data.get("view") != "faces":
        panel("Jarvis Fonts", Text("Shared aliases. Changing an alias updates every component that references it."))
        table = Table(expand=True, box=box.SIMPLE, padding=(0, 1), show_edge=False)
        table.add_column("Alias", style="bold cyan", width=8)
        table.add_column("Requested", ratio=1, overflow="fold")
        table.add_column("Selected", ratio=1, overflow="fold")
        table.add_column("Status", width=10)
        table.add_column("Used by", ratio=1, overflow="fold")
        for row in data.get("aliases", []):
            status = str(row.get("status") or "MISSING")
            color = {"EXACT": "green", "FALLBACK": "yellow", "SUBSTITUTED": "yellow"}.get(status, "red")
            selected = str(row.get("selected") or "—")
            if row.get("reason") and status != "EXACT":
                selected = f"{selected}\n{row['reason']}"
            table.add_row(row["alias"], str(row.get("requested")), selected,
                          Text(status, style=color), ", ".join(row.get("renderers") or []))
        panel("Alias overview", table if data.get("aliases") else Text("No aliases match this filter."))
    elif action == "list":
        panel("fonts list", Text(f"{data['count']} font faces · Matplotlib index\nRefreshed: {'yes' if data.get('refreshed') else 'no'}\nCache: {data.get('cache_dir', '—')}"))
        table = Table(expand=True, box=box.SIMPLE, padding=(0, 1), show_edge=False)
        table.add_column("Family", style="bold cyan", ratio=1, overflow="fold")
        table.add_column("Face", ratio=1, overflow="fold")
        table.add_column("ID", ratio=2, overflow="fold")
        table.add_column("Source", width=10)
        table.add_column("File", ratio=2, overflow="fold")
        for font in data["fonts"]:
            face = f"{font.get('actual_weight', font['weight'])} / {font.get('actual_style', font['style'])}"
            renderers = font.get("renderers") or {}
            if renderers:
                face += "\n" + ", ".join(
                    f"{name} {'ok' if item.get('compatible') else 'no'}"
                    for name, item in renderers.items()
                )
            table.add_row(
                str(font["family"]), face, str(font.get("id") or "—"),
                str(font.get("source") or ""), str(font["path"]),
            )
        panel("Available fonts", table if data["fonts"] else Text("No fonts match this filter."))
        managed_ids = [font for font in data["fonts"] if font.get("id")]
        if managed_ids:
            lines = "\n".join(
                f"{font['id']}\n  {font['family']}  {font.get('actual_weight', font['weight'])} / {font.get('actual_style', font['style'])}"
                for font in managed_ids
            )
            panel("Managed face ids", Text(lines))
    elif action == "resolve":
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(style="bold cyan", width=15)
        table.add_column(ratio=1, overflow="fold")
        for key in ("alias", "requested_family", "family", "status", "face", "file", "path", "source",
                    "weight", "style", "sha256", "version", "collection_index", "fallback", "fallback_reason",
                    "glyphs_missing"):
            if key in data:
                table.add_row(key.replace("_", " "), Text(str(data[key])))
        title = "fonts resolve · substituted" if data.get("fallback") or data.get("status") == "FALLBACK" else "fonts resolve · available"
        if data.get("ok") is False:
            title = "fonts resolve · rejected"
        panel(title, table)
    elif action in {"install", "remove"}:
        panel(f"fonts {action}", Text(str(data.get("message") or "Done")))
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(style="bold cyan", width=15)
        table.add_column(ratio=1, overflow="fold")
        for key in ("catalog", "dry_run", "downloaded", "sha256", "path", "id", "deleted"):
            if key in data:
                table.add_row(key, Text(str(data[key])))
        if data.get("uses"):
            table.add_row("uses", Text(", ".join(
                " ".join(part for part in (
                    f"@{item['alias']}" if item.get("alias") else "",
                    item.get("role") or "",
                    str(item.get("weight") or ""),
                    item.get("status") or "",
                ) if part)
                for item in data["uses"]
            )))
        if data.get("shared_with"):
            table.add_row("kept for", Text(", ".join(str(item) for item in data["shared_with"])))
        if data.get("dry_run") and data.get("files"):
            lines = []
            for item in data["files"]:
                lines.append(
                    f"{item.get('status', 'planned')}  {item.get('filename')}  "
                    f"{item.get('version') or ''}  {item.get('license') or ''}  {item.get('sha256')}"
                )
            table.add_row("plan", Text("\n".join(lines)))
        files = data.get("installed") or data.get("files") or data.get("unchanged")
        if files:
            table.add_row("files", Text(str(len(files) if isinstance(files, list) else files)))
        panel("Result", table)
    else:
        if data.get("diagnostics"):
            lines = []
            for item in data["diagnostics"]:
                line = f"{item.get('code', 'ERROR')}: {item.get('message', '')}"
                if item.get("pointer"):
                    line += f"\n  at {item['pointer']}"
                if item.get("hint"):
                    line += f"\n  {item['hint']}"
                lines.append(line)
            panel("Document", Text("\n\n".join(lines), style="red"))
        if "results" not in data:
            return console.file.getvalue()
        panel("fonts check", Text("All default fonts are available." if data["ok"] else "Some default fonts are missing.", style="green" if data["ok"] else "red"))
        table = Table(expand=True, box=box.SIMPLE, padding=(0, 1), show_edge=False)
        table.add_column("Status", width=10)
        table.add_column("Roles", style="bold cyan", ratio=1, overflow="fold")
        table.add_column("Font / file", ratio=2, overflow="fold")
        for result in data["results"]:
            available = result["available"]
            font = str(result.get("requested_family", result.get("family", "—")))
            detail = result.get("path", "") if available else result.get("error", "Missing font")
            if result.get("fallback"):
                font += f" → {result['family']}"
                detail = f"{result.get('fallback_reason', 'Helvetica unavailable; similar sans selected')}\n{detail}"
            status = result.get("status")
            if status not in {"EXACT", "FALLBACK", "SUBSTITUTED", "MISSING"}:
                status = "FALLBACK" if result.get("fallback") else "EXACT" if available else "MISSING"
            locations = [
                item.get("location") for item in result.get("uses") or []
                if isinstance(item, dict) and item.get("location")
            ]
            if locations:
                detail = "\n".join(locations[:12]) + (f"\n{detail}" if detail else "")
            color = {"EXACT": "green", "FALLBACK": "yellow", "SUBSTITUTED": "yellow"}.get(status, "red")
            table.add_row(Text(status, style=color),
                          ", ".join(str(role) for role in (result.get("roles") or []) if role),
                          Text(f"{font}\n{detail}"))
        panel("Required fonts", table)
        if not data["ok"]:
            panel("Next", Text(f"Install the requested font, or select an available family:\n{prog} list --filter STIX\n{prog} set families.sans STIXGeneral\n{prog} check"))
    return console.file.getvalue()
