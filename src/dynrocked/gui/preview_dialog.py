"""Dialog for tools with a live preview (spec.preview): the generated form on the left, the preview figure and
text on the right, updated whenever a parameter changes. 'Apply…' asks for confirmation and then runs the tool
with its 'apply' parameter set, which makes it write (e.g. the job's m42)."""
from __future__ import annotations

import dataclasses
import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..tools import ParamError, ToolError, ToolSpec
from . import theme
from .form import ParamForm

if TYPE_CHECKING:
    from .app import App

DEBOUNCE_MS = 250


class PreviewDialog(tk.Toplevel):
    def __init__(self, app: "App", spec: ToolSpec, presets: Optional[dict] = None):
        super().__init__(app)
        self.app, self.spec = app, spec
        self.title(spec.title)
        self.transient(app)
        self.geometry(f"1180x700+{app.winfo_rootx() + 40}+{app.winfo_rooty() + 30}")
        self.preview = None
        self._pending = None

        outer = ttk.PanedWindow(self, orient="horizontal")
        outer.pack(fill="both", expand=True, padx=12, pady=12)
        left = ttk.Frame(outer, padding=(0, 0, 10, 0))
        outer.add(left, weight=0)
        ttk.Label(left, text=spec.title, font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        if spec.summary:
            ttk.Label(left, text=spec.summary, foreground=theme.color("muted"), wraplength=380, justify="left").pack(anchor="w", pady=(0, 6))
        self.form = ParamForm(left, spec, blocks=app.block_choices, files=app.source_files, presets=presets,
                              on_change=self._schedule)
        self.form.pack(fill="x")
        self.message = ttk.Label(left, text="", wraplength=380, justify="left")
        self.message.pack(anchor="w", pady=(10, 0))
        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=(12, 0))
        self.apply_button = ttk.Button(buttons, text="Apply…", command=self.apply,
                                       style="Accent.TButton" if theme.has_sv_ttk() else "")
        self.apply_button.pack(side="right")
        ttk.Button(buttons, text="Close", command=self.destroy).pack(side="right", padx=(0, 8))

        right = ttk.Frame(outer)
        outer.add(right, weight=1)
        self.figure = Figure(figsize=(7, 4.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.text = tk.Text(right, height=10, wrap="none", relief="flat", font="TkFixedFont", state="disabled")
        self.text.pack(fill="x", pady=(6, 0))

        self.bind("<Escape>", lambda e: self.destroy())
        app.add_busy_listener(self._busy)
        app.session.subscribe(self._session_event)
        self.refresh()

    # ------------------------------------------------------------------ preview
    def _schedule(self) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._pending = self.after(DEBOUNCE_MS, self.refresh)

    def refresh(self) -> None:
        """Compute the preview for the current form values (in the GUI thread: previews are fast)."""
        self._pending = None
        if not self.winfo_exists():
            return
        try:
            params = self.form.get_params()
            self.preview = self.spec.preview(self.app.session, params)
        except (ParamError, ToolError, ValueError) as exc:
            self.preview = None
            self._say(str(exc), error=True)
            self._set_text("")
            self.figure.clear()
            self.canvas.draw_idle()
            self.apply_button.configure(state="disabled")
            return
        self._set_text(self.preview.text)
        self.figure.clear()
        if self.preview.draw:
            self.preview.draw(self.figure, theme.current())
        self.canvas.draw_idle()
        self.apply_button.configure(state="normal" if self.preview.can_apply and not self.app.runner.busy else "disabled")
        self._say("" if self.preview.can_apply else "Nothing to write.")

    def apply(self) -> None:
        if self.preview is None or not self.preview.can_apply:
            return
        if self.app.interactive and not messagebox.askyesno(self.spec.title, self.preview.confirm or "Write the changes?",
                                                            parent=self):
            return
        try:
            params = dataclasses.replace(self.form.get_params(), **{self.spec.apply_field: True})
        except ParamError as exc:
            self._say(str(exc), error=True)
            return
        self._say("Writing…")
        self.app.run_tool(self.spec, params, on_done=self._done,
                          on_error=lambda e: self._say(str(e), error=True))

    def _done(self, result) -> None:
        if self.winfo_exists():
            self._say(result.text.splitlines()[-1] if result.text else "Done.")
            self.refresh_later()

    def refresh_later(self) -> None:
        self.after(50, self.refresh)

    # ------------------------------------------------------------------ helpers
    def _say(self, text: str, error: bool = False) -> None:
        if self.winfo_exists():
            self.message.configure(text=text, foreground=theme.color("error" if error else "info"))

    def _set_text(self, text: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.configure(state="disabled")

    def _busy(self, busy: bool, label: str) -> None:
        if self.winfo_exists():
            ok = not busy and self.preview is not None and self.preview.can_apply
            self.apply_button.configure(state="normal" if ok else "disabled")

    def _session_event(self, event: str, bid: int) -> None:
        self.app.ui.post(lambda: self.winfo_exists() and (self.form.refresh_blocks(), self._schedule()))

    def destroy(self) -> None:
        if self._pending is not None:
            try:
                self.after_cancel(self._pending)
            except tk.TclError:
                pass
        self.app.remove_busy_listener(self._busy)
        self.app.session.unsubscribe(self._session_event)
        super().destroy()
        self.figure = self.canvas = None
