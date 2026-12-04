"""Build argparse sub-commands from tool specs (and the reverse: params -> command line)."""
from __future__ import annotations

import argparse
import dataclasses
import os
import shlex
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence

from ..tools import FieldInfo, ParamError, Registry, ToolSpec
from ..tools.params import validate_value


def _typed(info: FieldInfo):
    """argparse `type=` callable that converts and range-checks one value."""
    base = Path if info.type is Path else info.type

    def convert(text: str):
        try:
            value = base(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid {base.__name__} value: {text!r}") from None
        try:
            validate_value(dataclasses.replace(info, is_list=False), value)
        except ParamError as exc:
            raise argparse.ArgumentTypeError(str(exc).split(": ", 1)[-1]) from None
        return value

    convert.__name__ = base.__name__
    return convert


def _help(info: FieldInfo) -> str:
    parts = [info.help or info.label]
    if info.unit:
        parts.append(f"[{info.unit}]")
    if info.min is not None or info.max is not None:
        parts.append(f"(range {'' if info.min is None else info.min}..{'' if info.max is None else info.max})")
    if not info.required and info.default not in (None, "", False) and info.type is not bool:
        parts.append(f"(default: {info.default})")
    return " ".join(parts).replace("%", "%%")


def add_field(parser: argparse.ArgumentParser, info: FieldInfo) -> None:
    """Add one dataclass field as option (or positional). Absent options stay out of the namespace
    (default=SUPPRESS), so the dataclass defaults apply."""
    short = [f"-{info.short}"] if info.short else []
    if info.type is bool and not info.is_list:
        parser.add_argument(info.option, *short, dest=info.name, action=argparse.BooleanOptionalAction,
                            help=_help(info), default=argparse.SUPPRESS)
        return
    kwargs = dict(type=_typed(info), help=_help(info))
    if info.choices:
        kwargs["choices"] = info.choices
    else:
        kwargs["metavar"] = {"block": "BLOCK", "file_out": "FILE"}.get(info.kind, info.type.__name__.upper())
    if info.is_list:
        kwargs["nargs"] = "+"
    if info.positional:
        if not info.required:
            kwargs.update(nargs="*" if info.is_list else "?", default=info.default)
        parser.add_argument(info.name, **kwargs)
    else:
        parser.add_argument(info.option, *short, dest=info.name, required=info.required,
                            default=argparse.SUPPRESS, **kwargs)


def add_tool_parser(subparsers, spec: ToolSpec) -> argparse.ArgumentParser:
    p = subparsers.add_parser(spec.name, help=spec.summary, description=f"{spec.title}. {spec.summary}")
    if spec.inputs:
        p.add_argument("files", nargs="+", metavar="FILE", help="JANA file/folder or *.cif_pets (block 1, 2, ...)")
    for info in spec.fields:
        add_field(p, info)
    p.add_argument("--json", dest="_json", action="store_true", help="print the machine-readable result as JSON")
    p.set_defaults(_spec=spec)
    return p


def build_tool_commands(subparsers, registry: Registry) -> None:
    """Top-level tools as `dynrocked <tool>`, grouped tools as `dynrocked <group> <tool>`."""
    groups: Dict[str, object] = {}
    for spec in registry.all():
        if spec.group is None:
            add_tool_parser(subparsers, spec)
            continue
        if spec.group not in groups:
            gp = subparsers.add_parser(spec.group, help=f"{spec.group} tools")
            groups[spec.group] = gp.add_subparsers(dest=f"_{spec.group}_command", required=True,
                                                   metavar="TOOL", title=f"{spec.group} tools")
        add_tool_parser(groups[spec.group], spec)


def params_from_args(spec: ToolSpec, args: argparse.Namespace):
    provided = {f.name: getattr(args, f.name) for f in spec.fields if hasattr(args, f.name)}
    return spec.params_cls(**provided)


# ---------------------------------------------------------------- params -> command line
def command_args(spec: ToolSpec, params, files: Sequence = ()) -> List[str]:
    """Argument list equivalent to running the tool with `params` (without the program name)."""
    args = ([spec.group] if spec.group else []) + [spec.name] + [str(f) for f in files]
    for info in spec.fields:
        value = getattr(params, info.name)
        if value is None or (not info.required and value == info.default):
            continue
        items = value if info.is_list else [value]
        if info.type is bool and not info.is_list:
            args.append(info.option if value else "--no-" + info.option[2:])
            continue
        if info.positional:
            args += [str(v) for v in items]
        else:
            args += [info.option] + [str(v) for v in items]
    return args


def command_line(spec: ToolSpec, params, files: Sequence = (), prog: str = "dynrocked") -> str:
    """Shell-quoted command line ("copy as command" in the GUI)."""
    parts = [prog] + command_args(spec, params, files)
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)
