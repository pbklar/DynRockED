"""Dialog that shows the generated form of one tool and runs it."""
from __future__ import annotations

import dataclasses
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Optional

from ..tools import ParamError, ToolSpec
from . import theme
from .form import ParamForm

if TYPE_CHECKING:
    from .app import App


class ToolDialog(tk.Toplevel):
    def __init__(self, app: "App", spec: ToolSpec, presets: Optional[dict] = None):
        super().__init__(app)
        self.app, self.spec = app, spec
        self.title(spec.title)
        self.transient(app)
        self.resizable(True, False)

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=spec.title, font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        if spec.summary:
            ttk.Label(outer, text=spec.summary, foreground=theme.color("muted"), wraplength=480, justify="left").pack(anchor="w", pady=(0, 6))
        self.form = ParamForm(outer, spec, blocks=app.block_choices, files=app.source_files, presets=presets)
        self.form.pack(fill="x", expand=True)

        self.message = ttk.Label(outer, text="", wraplength=480, justify="left")
        self.message.pack(anchor="w", pady=(10, 0))
        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(12, 0))
        self.run_button = ttk.Button(buttons, text=spec.run_label, command=self.run, default="active")
        self.run_button.pack(side="right")
        self.action_buttons = {}
        for info in reversed(spec.action_fields):        # extra tasks of the tool (kind 'action')
            b = ttk.Button(buttons, text=info.label, command=lambda n=info.name: self.run(action=n))
            b.pack(side="right", padx=(0, 8))
            self.action_buttons[info.name] = b
        ttk.Button(buttons, text="Close", command=self.destroy).pack(side="right", padx=(0, 8))

        self.bind("<Return>", lambda e: self.run())
        self.bind("<Escape>", lambda e: self.destroy())
        app.add_busy_listener(self._busy)
        app.session.subscribe(self._session_event)
        self._busy(app.runner.busy, app.runner.label)
        self.update_idletasks()
        self.geometry(f"+{app.winfo_rootx() + 80}+{app.winfo_rooty() + 60}")

    def run(self, action: Optional[str] = None) -> None:
        """Run the tool; `action` = name of a parameter of kind 'action' that is set to True for this run."""
        try:
            params = self.form.get_params()
        except ParamError as exc:
            self._say(str(exc), error=True)
            return
        if action:
            params = dataclasses.replace(params, **{action: True})
        self._say("Running…")
        self.app.run_tool(self.spec, params, on_done=lambda r: self._say(r.text.splitlines()[0] if r.text else "Done."),
                          on_error=lambda e: self._say(str(e), error=True))

    # ------------------------------------------------------------------ helpers
    def _say(self, text: str, error: bool = False) -> None:
        if self.winfo_exists():
            self.message.configure(text=text, foreground=theme.color("error" if error else "info"))

    def _busy(self, busy: bool, label: str) -> None:
        if self.winfo_exists():
            for b in [self.run_button, *self.action_buttons.values()]:
                b.configure(state="disabled" if busy else "normal")

    def _session_event(self, event: str, bid: int) -> None:
        self.app.ui.post(lambda: self.winfo_exists() and self.form.refresh_blocks())

    def destroy(self) -> None:
        self.app.remove_busy_listener(self._busy)
        self.app.session.unsubscribe(self._session_event)
        super().destroy()
