"""Tool definition: name + parameter dataclass + run function, registered with a Registry.

Optional GUI hooks of a tool (the command line ignores them):
  prefill(session, block) -> dict   form values taken from the loaded JANA job (file names, folders ...)
  direct(session, block) -> bool    True: run at once with the prefilled values, no form
  preview(session, params) -> Preview   live text/figure while the form is edited; the dialog then offers an
                                    Apply button that runs the tool with the field of kind 'apply' set to True
  formats = ("jana",)               the right-click menu of blocks of these formats offers the tool
  gui = False                       command line only (the GUI has its own page for it, e.g. the Physics tab)
Parameters of kind 'action' (bool) become extra buttons in the tool's dialog: a click runs the tool with that
parameter set to True (CLI: --name).
"""
from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from ..core.datasets import Dataset
from ..core.session import Session
from .params import FieldInfo, describe_params, validate_params

log = logging.getLogger("dynrocked")


class ToolError(Exception):
    """A user-facing failure (bad input, missing data). The CLI prints it without traceback."""


@dataclass
class ToolResult:
    text: str = ""                                   # human readable report
    data: dict = field(default_factory=dict)         # machine readable (CLI --json)
    blocks: List[int] = field(default_factory=list)  # blocks created or changed


@dataclass
class Preview:
    """What a tool would do with the current parameters (shown live in the GUI)."""
    text: str
    draw: Optional[Callable[[Any, str], None]] = None   # draw(figure, theme) fills a matplotlib Figure
    can_apply: bool = False                             # is there anything to write?
    confirm: str = ""                                   # question shown before writing


@dataclass(frozen=True)
class ToolSpec:
    name: str                       # command name, e.g. 'merged-r'
    title: str                      # menu / window title
    summary: str                    # one line (CLI help)
    params_cls: type
    func: Callable[[Session, Any], Optional[ToolResult]]
    group: Optional[str] = None     # 'jana' -> `dynrocked jana <name>`; None -> `dynrocked <name>`
    category: str = "General"       # GUI menu section
    inputs: bool = True             # needs loaded data; CLI takes FILE arguments
    prefill: Optional[Callable[[Session, Optional[int]], dict]] = None
    direct: Optional[Callable[[Session, Optional[int]], bool]] = None
    preview: Optional[Callable[[Session, Any], Preview]] = None
    formats: Tuple[str, ...] = ()   # block formats whose right-click menu lists the tool
    gui: bool = True                # False: not in the GUI's Tools menu
    run_label: str = "Run"          # text of the dialog's main button

    @property
    def qualname(self) -> str:
        return f"{self.group}/{self.name}" if self.group else self.name

    @property
    def fields(self) -> list[FieldInfo]:
        return describe_params(self.params_cls)

    @property
    def apply_field(self) -> Optional[str]:
        return next((f.name for f in self.fields if f.kind == "apply"), None)

    @property
    def action_fields(self) -> list[FieldInfo]:
        """bool parameters shown as extra buttons (kind 'action')."""
        return [f for f in self.fields if f.kind == "action"]

    def run(self, session: Session, params) -> ToolResult:
        if not isinstance(params, self.params_cls):
            raise TypeError(f"{self.qualname} expects {self.params_cls.__name__}")
        validate_params(params)
        if self.inputs and not session.datasets:
            raise ToolError("no data loaded")
        log.info("Running %s", self.qualname)
        return self.func(session, params) or ToolResult()


def tool(name: str, *, params: type, title: str | None = None, group: str | None = None,
         category: str = "General", inputs: bool = True, summary: str | None = None, registry=None,
         prefill=None, direct=None, preview=None, formats: Tuple[str, ...] = (), gui: bool = True,
         run_label: str = "Run"):
    """Decorator: register `func(session, params) -> ToolResult` as a tool."""
    def decorate(func):
        from .registry import REGISTRY
        doc = inspect.getdoc(func) or ""
        spec = ToolSpec(name=name, title=title or name.replace("-", " ").capitalize(),
                        summary=summary or (doc.splitlines()[0] if doc else ""), params_cls=params,
                        func=func, group=group, category=category, inputs=inputs, prefill=prefill,
                        direct=direct, preview=preview, formats=tuple(formats), gui=gui, run_label=run_label)
        if inputs and any(f.positional for f in spec.fields):
            raise ValueError(f"{spec.qualname}: positional parameters cannot be combined with FILE arguments")
        if any(f.type is not bool or f.is_list for f in spec.action_fields):
            raise ValueError(f"{spec.qualname}: parameters of kind 'action' must be bool")
        if preview is not None and spec.apply_field is None:
            raise ValueError(f"{spec.qualname}: a tool with a preview needs a parameter of kind 'apply'")
        (REGISTRY if registry is None else registry).register(spec)     # an empty Registry is falsy
        func.spec = spec
        return func
    return decorate


def resolve_block(session: Session, block: int | None) -> Dataset:
    """Dataset for a 'block' parameter; None means the first loaded block."""
    if not session.datasets:
        raise ToolError("no data loaded")
    bid = min(session.datasets) if block is None else block
    if bid not in session.datasets:
        raise ToolError(f"block {bid} not found (loaded: {sorted(session.datasets)})")
    return session.datasets[bid]


# ------------------------------------------------------------------------------ the loaded JANA job
def job_dataset(session: Session, block: int | None) -> Dataset:
    """Block of a loaded JANA job (None: the first JANA block)."""
    if block is None:
        jana = [b for b, ds in sorted(session.datasets.items()) if ds.meta.source_format == "jana"]
        if not jana:
            raise ToolError("no JANA job loaded (open a job file, e.g. Job.m40 or Job.m42)")
        block = jana[0]
    ds = resolve_block(session, block)
    if ds.meta.source_format != "jana" or ds.meta.origin is None:
        raise ToolError(f"{ds.label()} is not a JANA job")
    return ds


def job_base(ds: Dataset) -> Path:
    """Job path without extension: Job.m42 -> Job (all job files share it)."""
    return ds.meta.origin.with_suffix("")


def job_file(ds: Dataset, ext: str, hint: str = "") -> Path:
    """<job>.<ext>, or ToolError if it does not exist."""
    path = job_base(ds).with_suffix(ext)
    if not path.is_file():
        raise ToolError(f"{path.name} not found next to the job{': ' + hint if hint else ''}")
    return path


def job_blocks(session: Session, ds: Dataset) -> List[Dataset]:
    """All loaded blocks that belong to the same JANA job as `ds`, in block order of the job."""
    same = [d for d in session.datasets.values() if d.meta.source_format == "jana" and d.meta.origin == ds.meta.origin]
    return sorted(same, key=lambda d: d.meta.source_block_id or 0)


def try_job(session: Session, block: int | None) -> Optional[Dataset]:
    """Like job_dataset, but None instead of an error (for prefill hooks)."""
    try:
        return job_dataset(session, block)
    except ToolError:
        return None


# ------------------------------------------------------------------------------ loaded PETS2 jobs
def pets_dataset(session: Session, block: int | None) -> Dataset:
    """Block of a loaded PETS2 job (None: the first one)."""
    if block is None:
        found = [b for b, ds in sorted(session.datasets.items()) if ds.meta.source_format == "pets2"]
        if not found:
            raise ToolError("no PETS2 job loaded (open a .pts2 file)")
        block = found[0]
    ds = resolve_block(session, block)
    if ds.meta.source_format != "pets2" or ds.meta.origin is None:
        raise ToolError(f"{ds.label()} is not a PETS2 job")
    return ds


def try_pets(session: Session, block: int | None) -> Optional[Dataset]:
    try:
        return pets_dataset(session, block)
    except ToolError:
        return None
