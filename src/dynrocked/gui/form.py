"""ParamForm: builds an input form from a tool's parameter dataclass (see dynrocked.tools.params).

    bool -> checkbox            Literal / choices -> read-only dropdown      kind 'block' -> block dropdown
    int  -> spinbox (bounds)    float / str / Path -> entry                  kind 'file_out' -> entry + Save as...
    list[X] -> entry, values separated by spaces (quotes allowed)

Required fields are marked with *. Problems are shown next to the field; get_params() raises ParamError.
"""
from __future__ import annotations

import shlex
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable, Dict, List, Optional, Tuple

from ..cli.generate import command_line
from ..tools import FieldInfo, ParamError, ToolSpec
from ..tools.params import validate_value
from . import theme

BlocksProvider = Callable[[], List[Tuple[int, str]]]
AUTO_BLOCK = "(first block)"


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return " ".join(shlex.quote(str(v)) if " " in str(v) else str(v) for v in value)
    return str(value)


class ParamForm(ttk.Frame):
    def __init__(self, parent, spec: ToolSpec, blocks: BlocksProvider = lambda: [],
                 files: Callable[[], List[str]] = lambda: [], presets: Optional[dict] = None,
                 on_change: Optional[Callable[[], None]] = None):
        super().__init__(parent)
        self.spec, self._blocks, self._files, self._on_change = spec, blocks, files, on_change
        # 'apply' and 'action' fields are buttons of the dialog, not form fields
        self.infos: List[FieldInfo] = [f for f in spec.fields if f.kind not in ("apply", "action")]
        self.vars: Dict[str, tk.Variable] = {}
        self.widgets: Dict[str, tk.Widget] = {}
        self._errors: Dict[str, ttk.Label] = {}
        self.columnconfigure(1, weight=1)

        row = 0
        for info in self.infos:
            ttk.Label(self, text=info.label + (" *" if info.required else "")).grid(
                row=row, column=0, sticky="nw", padx=(0, 10), pady=(8, 0))
            cell = ttk.Frame(self)
            cell.grid(row=row, column=1, sticky="ew", pady=(6, 0))
            cell.columnconfigure(0, weight=1)
            self._make_widget(cell, info)
            if info.unit:
                ttk.Label(self, text=info.unit, foreground=theme.color("muted")).grid(row=row, column=2, sticky="w", padx=(6, 0), pady=(8, 0))
            row += 1
            note = info.help + (f" (allowed: {info.min if info.min is not None else ''}"
                                f"..{info.max if info.max is not None else ''})"
                                if info.min is not None or info.max is not None else "")
            if note:
                ttk.Label(self, text=note, foreground=theme.color("muted"), wraplength=420, justify="left",
                          font=("TkDefaultFont", 8)).grid(row=row, column=1, columnspan=2, sticky="w")
            row += 1
            err = ttk.Label(self, text="", foreground=theme.color("error"), wraplength=420, justify="left")
            err.grid(row=row, column=1, columnspan=2, sticky="w")
            err.grid_remove()
            self._errors[info.name] = err
            row += 1

        self.preview = tk.StringVar()
        if self.infos:
            ttk.Separator(self).grid(row=row, column=0, columnspan=3, sticky="ew", pady=(12, 6))
            row += 1
        pv = ttk.Frame(self)
        pv.grid(row=row, column=0, columnspan=3, sticky="ew")
        pv.columnconfigure(1, weight=1)
        ttk.Label(pv, text="Command").grid(row=0, column=0, padx=(0, 10))
        ttk.Entry(pv, textvariable=self.preview, state="readonly", font="TkFixedFont").grid(row=0, column=1, sticky="ew")
        ttk.Button(pv, text="Copy", command=self.copy_command).grid(row=0, column=2, padx=(6, 0))

        known = {i.name for i in self.infos}
        for name, value in (presets or {}).items():
            if name in known:
                self.set_value(name, value)
        for var in self.vars.values():
            var.trace_add("write", lambda *_: self._changed())
        self._changed()

    # ------------------------------------------------------------------ widget factory
    def _make_widget(self, cell: ttk.Frame, info: FieldInfo) -> None:
        name = info.name
        if info.type is bool and not info.is_list:
            var = tk.BooleanVar(value=bool(info.default))
            w = ttk.Checkbutton(cell, variable=var)
        elif info.kind == "block":
            var = tk.StringVar(value=_fmt(info.default))
            w = ttk.Combobox(cell, textvariable=var, state="readonly", values=self._block_values(info))
            if info.default is None:
                var.set("" if info.required else AUTO_BLOCK)
        elif info.choices:
            var = tk.StringVar(value=_fmt(info.default))
            w = ttk.Combobox(cell, textvariable=var, state="readonly", values=[str(c) for c in info.choices])
        elif info.type is int and not info.is_list:
            var = tk.StringVar(value=_fmt(info.default))
            lo = info.min if info.min is not None else -10 ** 9
            hi = info.max if info.max is not None else 10 ** 9
            w = ttk.Spinbox(cell, textvariable=var, from_=lo, to=hi, increment=1, width=14)
        else:
            var = tk.StringVar(value=_fmt(info.default))
            w = ttk.Entry(cell, textvariable=var, width=14 if info.type in (int, float) else 44)
        w.grid(row=0, column=0, sticky="w" if info.type in (int, float, bool) else "ew")
        if info.kind == "file_out" or info.type is Path:
            ttk.Button(cell, text="Browse…", command=lambda i=info: self._browse(i)).grid(row=0, column=1, padx=(6, 0))
            w.grid_configure(sticky="ew")
        self.vars[name], self.widgets[name] = var, w

    def _block_values(self, info: FieldInfo) -> List[str]:
        values = [f"{bid}  {label}" for bid, label in self._blocks()]
        return values if info.required else [AUTO_BLOCK] + values

    def _browse(self, info: FieldInfo) -> None:
        current = self.vars[info.name].get()
        kw = dict(initialdir=str(Path(current).parent) if current else None, parent=self.winfo_toplevel())
        if info.kind == "file_out":
            ext = Path(current).suffix if current else ""
            path = filedialog.asksaveasfilename(defaultextension=ext, title=info.label, **kw,
                                                initialfile=Path(current).name if current else "",
                                                filetypes=([(f"{ext} files", f"*{ext}")] if ext else []) + [("All files", "*.*")])
        else:
            path = filedialog.askopenfilename(title=info.label, **kw)
        if path:
            self.vars[info.name].set(path)

    # ------------------------------------------------------------------ values
    def refresh_blocks(self) -> None:
        """Update block dropdowns after blocks were added or removed."""
        for info in self.infos:
            if info.kind == "block":
                self.widgets[info.name].configure(values=self._block_values(info))

    def set_value(self, name: str, value) -> None:
        info = next(i for i in self.infos if i.name == name)
        var = self.vars[name]
        if info.kind == "block":
            match = next((v for v in self._block_values(info) if v.split()[0] == str(value)), None)
            var.set(match or (AUTO_BLOCK if value is None else str(value)))
        elif info.type is bool and not info.is_list:
            var.set(bool(value))
        else:
            var.set(_fmt(value))

    def _read(self, info: FieldInfo):
        raw = self.vars[info.name].get()
        if info.type is bool and not info.is_list:
            return bool(raw)
        text = str(raw).strip()
        if info.kind == "block":
            if text in ("", AUTO_BLOCK):
                return None
            text = text.split()[0]
        if text == "":
            return [] if info.is_list and not info.required else ("" if info.default == "" else None)
        items = ([t.strip("\"'") for t in shlex.split(text, posix=False)] if info.is_list else [text])
        out = []
        for item in items:
            try:
                out.append(Path(item) if info.type is Path else info.type(item))
            except ValueError:
                kind = {int: "a whole number", float: "a number"}.get(info.type, "valid")
                raise ParamError(f"{info.label}: {item!r} is not {kind}") from None
        return out if info.is_list else out[0]

    def get_params(self):
        """Parameter dataclass from the form. Marks problem fields and raises ParamError."""
        values, problems = {}, 0
        for info in self.infos:
            try:
                value = self._read(info)
                validate_value(info, value)
                if info.required and value in (None, [], ""):
                    raise ParamError(f"{info.label}: required")
                values[info.name] = value
                self._show_error(info.name, "")
            except ParamError as exc:
                problems += 1
                self._show_error(info.name, str(exc).split(": ", 1)[-1])
        if problems:
            raise ParamError("1 parameter needs attention" if problems == 1 else f"{problems} parameters need attention")
        return self.spec.params_cls(**values)

    def _show_error(self, name: str, message: str) -> None:
        label = self._errors[name]
        label.configure(text=message)
        label.grid() if message else label.grid_remove()

    # ------------------------------------------------------------------ command preview
    def _changed(self) -> None:
        try:
            params = self.get_params()
            self.preview.set(command_line(self.spec, params, self._files() if self.spec.inputs else ()))
        except ParamError:
            self.preview.set("(complete the form to see the equivalent command)")
        if self._on_change:
            self._on_change()

    def destroy(self) -> None:
        # drop the Tcl variables here, in the main thread: if a garbage collection in a worker thread
        # freed them instead, tkinter would complain ("main thread is not in main loop")
        self._on_change = None
        super().destroy()
        self.vars.clear()
        self.widgets.clear()

    def copy_command(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.preview.get())
