"""Log pane: shows everything sent to the `dynrocked` logger plus tool results."""
from __future__ import annotations

import logging
import time
import tkinter as tk
from tkinter import ttk

from . import theme
from .uiqueue import UiQueue


class LogPane(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Log").pack(side="left", padx=(6, 12))
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="right", padx=4, pady=2)
        ttk.Button(bar, text="Copy", command=self.copy).pack(side="right", pady=2)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.text = tk.Text(body, height=8, wrap="word", state="disabled", relief="flat", borderwidth=0,
                            font="TkFixedFont", padx=6, pady=4)
        scroll = ttk.Scrollbar(body, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.apply_colors()

    def apply_colors(self) -> None:
        """Call after a theme change."""
        for tag, key in (("time", "time"), ("WARNING", "warn"), ("ERROR", "error"), ("RESULT", "info")):
            self.text.tag_configure(tag, foreground=theme.color(key))

    def append(self, level: str, message: str) -> None:
        stamp = time.strftime("%H:%M:%S ")
        at_end = self.text.yview()[1] >= 0.999
        self.text.configure(state="normal")
        self.text.insert("end", stamp, "time")
        self.text.insert("end", message.rstrip() + "\n", level if level in ("WARNING", "ERROR", "RESULT") else ())
        self.text.configure(state="disabled")
        if at_end:
            self.text.see("end")

    def contents(self) -> str:
        return self.text.get("1.0", "end-1c")

    def clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.contents())


class TkLogHandler(logging.Handler):
    """Forwards log records (any thread) to a LogPane (main thread)."""

    def __init__(self, ui: UiQueue, pane: LogPane, level=logging.INFO):
        super().__init__(level)
        self.ui, self.pane = ui, pane

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg += "\n" + (self.formatter or logging.Formatter()).formatException(record.exc_info)
            self.ui.post(self.pane.append, record.levelname, msg)
        except Exception:
            self.handleError(record)
