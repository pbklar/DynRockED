"""Command line entry point: `dynrocked <tool> ...` / `dynrocked <group> <tool> ...`.

The sub-commands are generated from the tool registry (see dynrocked.tools); nothing tool-specific lives here.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys

from .. import __version__
from ..core.session import Session
from ..tools import REGISTRY, ParamError, Registry, ToolError, discover
from .generate import build_tool_commands, params_from_args


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x if isinstance(x, (str, int, float, bool, type(None))) else str(x)


def cmd_tools(args) -> int:
    for category, specs in args._registry.by_category().items():
        print(f"{category}:")
        for s in specs:
            print(f"  {s.qualname.replace('/', ' '):<22} {s.summary}")
    return 0


def cmd_gui(args) -> int:
    from ..gui.app import main as gui_main            # imported lazily: the CLI itself never needs tkinter
    return gui_main(args.files)


def run_tool_command(args) -> int:
    spec = args._spec
    session = Session()
    try:
        for path in getattr(args, "files", []):
            session.load(path)
        result = spec.run(session, params_from_args(spec, args))
    except (ToolError, ParamError, FileNotFoundError, ValueError) as exc:
        print(f"dynrocked: error: {exc}", file=sys.stderr)
        return 1
    if args._json:
        print(json.dumps(_jsonable(result.data), indent=2))
    elif result.text:
        print(result.text)
    return 0


def build_parser(registry: Registry = REGISTRY) -> argparse.ArgumentParser:
    discover(registry)
    p = argparse.ArgumentParser(prog="dynrocked", description="Electron-diffraction toolkit")
    p.add_argument("--version", action="version", version=f"DynRockED {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    t = sub.add_parser("tools", help="list all available tools")
    t.set_defaults(func=cmd_tools, _registry=registry)
    g = sub.add_parser("gui", help="open the graphical interface")
    g.add_argument("files", nargs="*", help="JANA job / cif_pets files to open at start")
    g.set_defaults(func=cmd_gui)
    build_tool_commands(sub, registry)
    p.set_defaults(func=run_tool_command)
    return p


def _tolerant_output() -> None:
    """Consoles with a legacy code page (cp1252 ...) cannot print θ, Å or ⁻: replace such characters instead of
    failing."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv=None) -> int:
    _tolerant_output()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
