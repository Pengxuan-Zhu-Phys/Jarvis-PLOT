#!/usr/bin/env python3

import sys


def main(argv=None, *, prog="jplot"):
    """Entry point: verb router in front, bare-path render behind.

    A bare path starts a render. Other commands load their own dependencies
    on demand so that help and discovery can run without Matplotlib.
    """
    from jarvisplot.verbs import route

    tokens = list(sys.argv[1:] if argv is None else argv)
    if {"-v", "-V", "--version"}.intersection(tokens) and set(tokens) <= {"-v", "-V", "--version", "--json"}:
        from jarvisplot.version import get_version

        version = get_version()
        if "--json" in tokens:
            import json
            print(json.dumps({"ok": True, "command": "version", "name": "Jarvis-PLOT",
                              "version": version}, indent=2))
        else:
            print(f"Jarvis-PLOT {version}")
        return 0
    handled, code = route(tokens, prog=prog)
    if handled:
        return code

    from jarvisplot.agent_io import system_exit_code
    from jarvisplot.core import JarvisPLOT
    from jarvisplot.cache_registry import CacheUsageError

    from jarvisplot.data_loader_hdf5 import RenameConflict

    jp = JarvisPLOT(prog=prog, argv=tokens)
    try:
        jp.init()
    except SystemExit as exc:
        return system_exit_code(exc)
    except (CacheUsageError, RenameConflict) as exc:
        import os
        from rich.console import Console
        from rich.panel import Panel
        from rich.text import Text

        Console(stderr=True, no_color=bool(os.environ.get("NO_COLOR"))).print(
            Panel(Text(str(exc)), title=Text(prog), title_align="left", border_style="red"))
        if "--debug" in tokens or "-d" in tokens:
            import traceback
            traceback.print_exc()
        return 2
    return 0
