"""Parameter dataclasses: ONE definition drives the CLI, the GUI form and validation.

    @params
    class FilterParams:
        block: int | None = param(None, label="Block", kind="block")
        where: str = param(label="Filter", help="e.g. 'DSg > 0.0025 and g < 1.3'")   # no default -> required
        keep_original: bool = param(True, label="Keep original block")
        rc_limit: float = param(1.0, label="Limit", unit="1/A", min=0)

Field metadata understood by the generators:
    label, help, unit, min, max, choices, kind ('block' | 'file_out' | 'apply' | 'action' | None), positional, short
Choices can also come from typing.Literal[...]; Optional/`X | None` make a value optional.
"""
from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

KINDS = (None, "block", "file_out", "apply", "action")
# 'apply': bool that makes a tool write; the GUI asks via an Apply button
# 'action': bool that switches the tool to a second task; the GUI shows it as an extra button


class ParamError(ValueError):
    """A parameter value is missing or out of range."""


def params(cls):
    """Decorator: dataclass with keyword-only fields (so required fields may follow optional ones)."""
    return dataclass(kw_only=True)(cls)


def param(default: Any = MISSING, *, label: str | None = None, help: str = "", unit: str | None = None,
          min: float | None = None, max: float | None = None, choices: tuple | None = None,
          kind: str | None = None, positional: bool = False, short: str | None = None):
    """A dataclass field with GUI/CLI metadata. Without `default` the parameter is required."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    meta = dict(label=label, help=help, unit=unit, min=min, max=max, choices=choices,
                kind=kind, positional=positional, short=short)
    if default is MISSING:
        return field(metadata=meta)
    if isinstance(default, (list, dict, set)):
        return field(default_factory=lambda d=default: type(d)(d), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass(frozen=True)
class FieldInfo:
    name: str
    label: str
    help: str
    type: type                   # int | float | str | bool | Path (element type for lists)
    required: bool
    default: Any                 # None for required fields
    is_list: bool = False
    choices: tuple | None = None
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    kind: str | None = None
    positional: bool = False
    short: str | None = None

    @property
    def option(self) -> str:
        return "--" + self.name.replace("_", "-")


def _unwrap(tp):
    """-> (base type, optional, is_list, choices)"""
    optional = is_list = False
    choices = None
    while True:
        origin = get_origin(tp)
        if origin in (Union, types.UnionType):
            args = [a for a in get_args(tp) if a is not type(None)]
            optional = optional or len(args) < len(get_args(tp))
            if len(args) != 1:
                raise TypeError(f"unsupported union type {tp}")
            tp = args[0]
        elif origin is Literal:
            vals = get_args(tp)
            choices = vals
            tp = type(vals[0])
            break
        elif origin in (list, typing.List):
            is_list = True
            tp = get_args(tp)[0]
        else:
            break
    if tp not in (int, float, str, bool, Path):
        raise TypeError(f"unsupported parameter type {tp!r}")
    return tp, optional, is_list, choices


def describe_params(cls) -> list[FieldInfo]:
    """Everything a CLI or GUI generator needs to know about the fields of a params dataclass."""
    hints = get_type_hints(cls)
    infos = []
    for f in dataclasses.fields(cls):
        base, optional, is_list, lit_choices = _unwrap(hints[f.name])
        m = f.metadata
        has_default = f.default is not MISSING or f.default_factory is not MISSING
        default = (f.default if f.default is not MISSING else
                   f.default_factory() if f.default_factory is not MISSING else None)
        infos.append(FieldInfo(
            name=f.name, label=m.get("label") or f.name.replace("_", " ").capitalize(),
            help=m.get("help", ""), type=base, required=not has_default and not optional,
            default=default, is_list=is_list, choices=m.get("choices") or lit_choices,
            min=m.get("min"), max=m.get("max"), unit=m.get("unit"), kind=m.get("kind"),
            positional=m.get("positional", False), short=m.get("short")))
    return infos


def validate_value(info: FieldInfo, value) -> None:
    """Raise ParamError if `value` is not acceptable for the field."""
    if value is None:
        if info.required:
            raise ParamError(f"{info.name}: value required")
        return
    for v in (value if info.is_list else [value]):
        if info.choices is not None and v not in info.choices:
            raise ParamError(f"{info.name}: {v!r} is not one of {list(info.choices)}")
        if info.type in (int, float) and not isinstance(v, bool):
            if info.min is not None and v < info.min:
                raise ParamError(f"{info.name}: {v} is below the minimum {info.min}")
            if info.max is not None and v > info.max:
                raise ParamError(f"{info.name}: {v} is above the maximum {info.max}")


def validate_params(obj) -> None:
    for info in describe_params(type(obj)):
        validate_value(info, getattr(obj, info.name))
