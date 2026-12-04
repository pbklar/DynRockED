"""Notebook tab for rocking curves: overview grid of profiles, detail plot of one reflection.

The job is the one written by the rocking-curve simulator (`rocking simulate`, run in Jana2006). Loading reads the .allint files in the
worker thread; the figures come from dynrocked.plotting.rocking, the same builders as the profile plots.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..io.rocking import RockingJob
from ..ops.plotdata import PlotError, parse_hkl
from ..ops.rocking import RockingCurves, read_rocking_curves, write_profiles_csv
from ..plotting.rocking import rocking_detail_figure, rocking_overview_figure
from . import theme

if TYPE_CHECKING:
    from .app import App

OVERVIEW = "overview"


class RockingTab(ttk.Frame):
    kind = "rocking"

    def __init__(self, parent: ttk.Notebook, app: "App", job: Optional[Path] = None):
        super().__init__(parent)
        self.app = app
        self.title = "Rocking"
        self.rc: Optional[RockingCurves] = None
        self.selected: Optional[Tuple[int, int, int]] = None          # None: overview grid
        self._rows: dict = {}

        self.job_var, self.hkl_var = tk.StringVar(), tk.StringVar()
        self.size_var, self.usable_var = tk.StringVar(value="4"), tk.BooleanVar(value=False)
        self._vars = [self.job_var, self.hkl_var, self.size_var, self.usable_var]

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=(8, 0))
        row = ttk.Frame(controls)
        row.pack(fill="x")
        ttk.Label(row, text="Job").pack(side="left")
        entry = ttk.Entry(row, textvariable=self.job_var)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 6))
        entry.bind("<Return>", lambda e: self.load())
        ttk.Button(row, text="Browse…", command=self._browse).pack(side="left")
        ttk.Button(row, text="Load", style="Accent.TButton" if theme.has_sv_ttk() else "",
                   command=self.load).pack(side="left", padx=6)
        ttk.Button(row, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="left")

        row2 = ttk.Frame(controls)
        row2.pack(fill="x", pady=(6, 0))
        ttk.Button(row2, text="Overview", command=self.show_overview).pack(side="left")
        ttk.Label(row2, text="Grid").pack(side="left", padx=(10, 0))
        ttk.Spinbox(row2, textvariable=self.size_var, from_=1, to=8, width=3,
                    command=self._size_changed).pack(side="left", padx=4)
        ttk.Label(row2, text="hkl").pack(side="left", padx=(10, 0))
        hkl = ttk.Entry(row2, textvariable=self.hkl_var, width=12)
        hkl.pack(side="left", padx=4)
        hkl.bind("<Return>", lambda e: self.go_to_hkl())
        ttk.Button(row2, text="Show", command=self.go_to_hkl).pack(side="left")
        ttk.Button(row2, text="Save CSV…", command=self._save_csv_dialog).pack(side="right")
        self.message = ttk.Label(controls, text="Choose the job written by the rocking-curve simulator, after Jana2006 has run it.",
                                 foreground=theme.color("muted"))
        self.message.pack(anchor="w", pady=(4, 0))

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        left = ttk.Frame(body)
        usable = ttk.Checkbutton(left, text="Only usable (RSg, DSg within limits)", variable=self.usable_var,
                                 command=self._fill_list)
        usable.pack(anchor="w", padx=4, pady=(2, 2))
        listbox = ttk.Frame(left)
        listbox.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(listbox, columns=("hkl", "Sg", "use"), show="headings", selectmode="browse", height=12)
        for name, text, width, anchor in (("hkl", "hkl (by |Sg|)", 110, "w"), ("Sg", "Sg", 70, "e"), ("use", "use", 40, "center")):
            self.tree.heading(name, text=text)
            self.tree.column(name, width=width, anchor=anchor, stretch=name == "hkl")
        scroll = ttk.Scrollbar(listbox, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._row_selected)
        body.add(left, weight=0)

        right = ttk.Frame(body)
        self.figure = Figure(figsize=(6.5, 4.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        body.add(right, weight=1)

        self._empty()
        if job:
            self.load(job)

    # ------------------------------------------------------------------ loading
    def _browse(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Rocking-curve job (m42)",
                                          filetypes=[("JANA m42", "*.m42"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load(self, path=None) -> bool:
        """Read the .allint files of the job (worker thread); returns False if the app is busy."""
        if path is not None:
            self.job_var.set(str(path))
        text = self.job_var.get().strip().strip('"')
        if not text:
            self._say("Enter or browse for the new job (.m42).", error=True)
            return False

        def work():
            return read_rocking_curves(RockingJob.load(Path(text)))

        def done(rc: RockingCurves):
            if self.winfo_exists():
                self.set_curves(rc)

        def failed(exc: Exception):
            if self.winfo_exists():
                self._say(str(exc).strip("'\""), error=True)

        if not self.app.runner.run(f"Reading rocking curves of {Path(text).name}", work, done, failed):
            self._say("Busy: wait for the running task to finish", error=True)
            return False
        return True

    def set_curves(self, rc: RockingCurves) -> None:
        self.rc = rc
        j, t = rc.job, rc.table
        self.title = f"Rocking b{j.block}f{j.frame}"
        self.app.notebook.tab(self, text=self.title)
        self._say(f"{len(t)} rocking curves of block {j.block}, frame {j.frame} ({j.steps} points); "
                  f"{int(t['use'].sum())} usable (RSg <= {j.rsg_max:g}, DSg >= {j.dsg_min:g}). "
                  f"Select a reflection, or press Overview.")
        self._fill_list()
        self.show_overview()

    # ------------------------------------------------------------------ list
    def _fill_list(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._rows = {}
        if self.rc is None:
            return
        t = self.rc.table
        for hkl in self.rc.by_abs_sg():
            row = t.iloc[self.rc.index(hkl)]
            if self.usable_var.get() and not row.use:
                continue
            iid = self.tree.insert("", "end", values=(f"{hkl[0]} {hkl[1]} {hkl[2]}", f"{row.Sg:.4f}",
                                                      "✓" if row.use else ""))
            self._rows[iid] = hkl
        if self.selected is not None and self.selected not in self._rows.values():
            self.selected = None
            self.redraw()

    def _row_selected(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel and sel[0] in self._rows:
            self.select(self._rows[sel[0]])

    # ------------------------------------------------------------------ views
    def select(self, hkl: Tuple[int, int, int]) -> None:
        """Show the detail plot of one reflection."""
        if self.rc is None:
            return
        self.selected = tuple(hkl)
        self.hkl_var.set(" ".join(map(str, hkl)))
        for iid, h in self._rows.items():
            if h == self.selected and self.tree.selection() != (iid,):
                self.tree.selection_set(iid)
                self.tree.see(iid)
        self.redraw()

    def show_overview(self) -> None:
        self.selected = None
        if self.tree.selection():
            self.tree.selection_remove(self.tree.selection())
        self.redraw()

    def go_to_hkl(self) -> None:
        if self.rc is None:
            self._say("Load a job first.", error=True)
            return
        try:
            hkl = parse_hkl(self.hkl_var.get())
            self.rc.index(hkl)
        except PlotError as exc:
            self._say(str(exc), error=True)
            return
        except KeyError as exc:
            self._say(str(exc).strip("'\""), error=True)
            return
        self.select(hkl)

    def _size_changed(self) -> None:
        if self.selected is None:
            self.redraw()

    def redraw(self) -> None:
        if self.rc is None:
            self._empty()
        elif self.selected is None:
            try:
                size = max(1, min(8, int(self.size_var.get())))
            except ValueError:
                size = 4
            rocking_overview_figure(self.rc, size, theme=theme.current(), figure=self.figure)
        else:
            rocking_detail_figure(self.rc, self.selected, theme=theme.current(), figure=self.figure)
        self.canvas.draw_idle()

    def _empty(self) -> None:
        from ..plotting.style import look
        lk = look(theme.current())
        self.figure.clear()
        self.figure.set_facecolor(lk.surface)
        self.figure.text(0.5, 0.5, "No rocking curves loaded", ha="center", va="center", color=lk.ink2)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ export
    def save_csv(self, path) -> Path:
        if self.rc is None:
            raise ValueError("no rocking curves loaded")
        return write_profiles_csv(self.rc, path)

    def _save_csv_dialog(self) -> None:
        if self.rc is None:
            self._say("Load a job first.", error=True)
            return
        job = Path(self.rc.job.job)
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="Save profiles", defaultextension=".csv",
                                            initialdir=str(job.parent), initialfile=job.stem + "_profiles.csv",
                                            filetypes=[("CSV (Excel)", "*.csv")])
        if path:
            self._say(f"Written: {self.save_csv(path)}")

    # ------------------------------------------------------------------ app hooks
    def _say(self, text: str, error: bool = False) -> None:
        self.message.configure(text=text, foreground=theme.color("error" if error else "muted"))

    def on_session_changed(self) -> None:          # rocking curves do not depend on the session
        pass

    def on_theme_changed(self) -> None:
        self.message.configure(foreground=theme.color("muted"))
        self.redraw()

    def destroy(self) -> None:
        super().destroy()
        self.figure = self.canvas = self.toolbar = self.rc = None
        self._vars.clear()
        self.job_var = self.hkl_var = self.size_var = self.usable_var = None
