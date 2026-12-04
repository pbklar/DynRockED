"""Notebook tab for the PETS2 distortion viewer: the plots sit in the tab, the sliders open in their own window
(as in the original program)."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..io.pts import read_distortions
from ..ops.distortions import DistortionModel, model_from_block, sample_model
from ..plotting.distortion import DistortionExplorer
from ..plotting.style import look
from . import theme

if TYPE_CHECKING:
    from .app import App


class DistortionTab(ttk.Frame):
    kind = "distortions"

    def __init__(self, parent: ttk.Notebook, app: "App", path: Optional[Path] = None):
        super().__init__(parent)
        self.app = app
        self.title = "Distortions"
        self.explorer: Optional[DistortionExplorer] = None
        self.window: Optional[tk.Toplevel] = None
        self.canvas_c: Optional[FigureCanvasTkAgg] = None
        self.path_var = tk.StringVar()
        self._vars = [self.path_var]

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=(8, 0))
        ttk.Label(controls, text="PETS2 file").pack(side="left")
        entry = ttk.Entry(controls, textvariable=self.path_var)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 6))
        entry.bind("<Return>", lambda e: self.load())
        ttk.Button(controls, text="Browse…", command=self._browse).pack(side="left")
        ttk.Button(controls, text="Load", style="Accent.TButton" if theme.has_sv_ttk() else "",
                   command=self.load).pack(side="left", padx=6)
        ttk.Button(controls, text="Demo", command=self.load_demo).pack(side="left")
        ttk.Button(controls, text="Sliders…", command=self.show_controls).pack(side="left", padx=6)
        ttk.Button(controls, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="left")
        self.message = ttk.Label(self, text="Load a PETS2 file with a distortions block, or start the demo.",
                                 foreground=theme.color("muted"))
        self.message.pack(anchor="w", padx=10, pady=(4, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.fig_p = Figure(figsize=(12, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig_p, master=body)
        self.toolbar = NavigationToolbar2Tk(self.canvas, body, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._empty()
        if path:
            self.load(path)

    # ------------------------------------------------------------------ loading
    def _empty(self) -> None:
        lk = look(theme.current())
        self.fig_p.clear()
        self.fig_p.set_facecolor(lk.surface)
        self.fig_p.text(0.5, 0.5, "No distortion model loaded", ha="center", va="center", color=lk.ink2)
        self.canvas.draw_idle()

    def _browse(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="PETS2 file",
                                          filetypes=[("PETS2", "*.pts *.pts2 *.pt2"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load(self, path=None) -> bool:
        if path is not None:
            self.path_var.set(str(path))
        text = self.path_var.get().strip().strip('"')
        if not text:
            self._say("Enter or browse for a PETS2 file.", error=True)
            return False
        try:
            model = model_from_block(read_distortions(Path(text)))
        except (ValueError, OSError) as exc:
            self._say(str(exc), error=True)
            return False
        self.start(model, f"PETS2 distortions: {Path(text).name}")
        self._say("; ".join(model.notes) or f"{model.units}, calibration {model.calibration:g} 1/A per pixel")
        return True

    def load_demo(self) -> None:
        self.start(sample_model(), "Demo: starts from the example values of a PETS2 file")
        self._say("Teaching mode: example values; move the sliders to see their effect.")

    # ------------------------------------------------------------------ explorer
    def start(self, source: DistortionModel, title: str = "", shape: str = "rings", k: float = 5.0,
              rmax: float = 400.0) -> None:
        """(Re)build plots and sliders for a model."""
        self._source, self._title = source, title
        self._close_window()
        self.fig_p.clear()
        self.fig_c = Figure(figsize=(14, 8.5), dpi=100)
        self.explorer = DistortionExplorer(self.fig_p, self.fig_c, source, shape, k, rmax, theme.current(), title)
        self.canvas.draw_idle()
        self.show_controls()

    def show_controls(self) -> None:
        if self.explorer is None:
            self._say("Load a file or start the demo first.", error=True)
            return
        if self.window is not None and self.window.winfo_exists():
            self.window.lift()
            return
        self.window = tk.Toplevel(self)
        self.window.title("Distortion parameters")
        self.window.geometry("1200x740")
        self.canvas_c = FigureCanvasTkAgg(self.explorer.fig_c, master=self.window)
        self.canvas_c.get_tk_widget().pack(fill="both", expand=True)
        self.canvas_c.draw_idle()
        self.window.protocol("WM_DELETE_WINDOW", self._close_window)

    def _close_window(self) -> None:
        if self.window is not None and self.window.winfo_exists():
            self.window.destroy()
        self.window = self.canvas_c = None

    # ------------------------------------------------------------------ app hooks
    def _say(self, text: str, error: bool = False) -> None:
        self.message.configure(text=text, foreground=theme.color("error" if error else "muted"))

    def on_session_changed(self) -> None:
        pass

    def on_theme_changed(self) -> None:
        self.message.configure(foreground=theme.color("muted"))
        if self.explorer is None:
            self._empty()
            return
        values = self.explorer.values()
        shape = self.explorer.shape_radio.value_selected
        self.start(self.explorer.model(), self._title, shape, values["exag"], values["rmax"])

    def destroy(self) -> None:
        self._close_window()
        self.explorer = None
        super().destroy()
        self.fig_p = self.canvas = self.toolbar = None
        self._vars.clear()
        self.path_var = None
