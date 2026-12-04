"""Notebook tab: a*, b*, c* of all loaded crystals as an interactive 3D overlay and an equal-area pole figure.

Load many cif_pets files (button or File menu); clusters of one axis show a preferred orientation. The 3D view
rotates with the mouse (use the toolbar to zoom)."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..ops.orientation import orientation_set
from ..plotting.orientation import VIEWS, orientation_figure
from ..plotting.style import look
from . import theme

if TYPE_CHECKING:
    from .app import App


class OrientationTab(ttk.Frame):
    kind = "orientations"

    def __init__(self, parent: ttk.Notebook, app: "App"):
        super().__init__(parent)
        self.app = app
        self.title = "Orientations"
        self.view_var, self.reference_var = tk.StringVar(value="both"), tk.StringVar(value="zero")
        self.lines_var = tk.BooleanVar(value=True)
        self._vars = [self.view_var, self.reference_var, self.lines_var]

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=(8, 0))
        ttk.Label(controls, text="View").pack(side="left")
        view = ttk.Combobox(controls, textvariable=self.view_var, values=list(VIEWS), state="readonly", width=8)
        view.pack(side="left", padx=(4, 10))
        ttk.Label(controls, text="Orientation").pack(side="left")
        ref = ttk.Combobox(controls, textvariable=self.reference_var, values=["zero", "mid"], state="readonly", width=6)
        ref.pack(side="left", padx=(4, 10))
        ttk.Checkbutton(controls, text="Axes are lines", variable=self.lines_var, command=self.redraw).pack(side="left")
        ttk.Button(controls, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="right")
        ttk.Button(controls, text="Load cif_pets…", command=self._load).pack(side="right", padx=6)
        for box in (view, ref):
            box.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        self.message = ttk.Label(self, text="", foreground=theme.color("muted"))
        self.message.pack(anchor="w", padx=10, pady=(4, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.figure = Figure(figsize=(10, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=body)
        self.toolbar = NavigationToolbar2Tk(self.canvas, body, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.redraw()

    def _load(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.winfo_toplevel(), title="cif_pets files",
                                            filetypes=[("PETS cif_pets", "*.cif_pets"), ("All files", "*.*")])
        if paths:
            self.app.open_paths(list(paths))

    def redraw(self) -> None:
        try:
            sets = orientation_set(list(self.app.session.datasets.values()), self.reference_var.get())
        except ValueError:
            lk = look(theme.current())
            self.figure.clear()
            self.figure.set_facecolor(lk.surface)
            self.figure.text(0.5, 0.5, "Load cif_pets files to see their orientations", ha="center", va="center",
                             color=lk.ink2)
            self.message.configure(text="")
            self.canvas.draw_idle()
            return
        orientation_figure(sets, view=self.view_var.get(), axial=self.lines_var.get(), theme=theme.current(),
                           figure=self.figure)
        n = len(sets.names)
        self.message.configure(text=f"{n} crystal{'s' if n != 1 else ''}; a* blue, b* orange, c* green",
                               foreground=theme.color("muted"))
        self.canvas.draw_idle()

    def on_session_changed(self) -> None:
        self.redraw()

    def on_theme_changed(self) -> None:
        self.redraw()

    def destroy(self) -> None:
        super().destroy()
        self.figure = self.canvas = self.toolbar = None
        self._vars.clear()
        self.view_var = self.reference_var = self.lines_var = None
