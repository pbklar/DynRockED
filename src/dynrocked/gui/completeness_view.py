"""Notebook tab: completeness of the loaded PETS2 jobs combined (dynrocked.ops.completeness).

A check box per PETS2 job chooses the data sets; "Recalculate" reads their <job>.cif_pets (cached, in the worker
thread) and shows the combined statistics by resolution shell, a table per data set (completeness alone, unique
reflections only this data set contributes) and a plot of the completeness per shell.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..io import pts as ptsio
from ..ops.completeness import CompletenessResult, PetsReflections, combined_completeness, read_pets_reflections
from ..ops.pointgroups import CENTERINGS, LAUE_CLASSES, LAUE_LABELS
from ..plotting.pets import completeness_figure
from . import theme

if TYPE_CHECKING:
    from .app import App

FROM_JOB = "(as in PETS2)"


class CompletenessTab(ttk.Frame):
    kind = "completeness"

    def __init__(self, parent: ttk.Notebook, app: "App"):
        super().__init__(parent)
        self.app = app
        self.title = "Completeness"
        self.result: Optional[CompletenessResult] = None
        self.checks: Dict[int, tk.BooleanVar] = {}               # block id -> chosen
        self._cache: Dict[Tuple[str, float], PetsReflections] = {}
        self._labels = {LAUE_LABELS[k]: k for k in LAUE_CLASSES}

        self.laue_var, self.centering_var = tk.StringVar(value=FROM_JOB), tk.StringVar(value=FROM_JOB)
        self.dmax_var, self.shells_var = tk.StringVar(), tk.StringVar(value="10")
        self.spacing_var = tk.StringVar(value="volume")
        accent = "Accent.TButton" if theme.has_sv_ttk() else ""

        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=(8, 0))
        row = ttk.Frame(top)
        row.pack(fill="x")
        for label, var, values, width in (
                ("Laue class", self.laue_var, [FROM_JOB] + list(self._labels), 28),
                ("Centring", self.centering_var, [FROM_JOB] + list(CENTERINGS), 14),
                ("Shells of equal", self.spacing_var, ["volume", "width"], 8)):
            ttk.Label(row, text=label).pack(side="left", padx=(0, 4))
            ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=width).pack(side="left",
                                                                                               padx=(0, 12))
        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="d*max (1/Å, empty: from the jobs)").pack(side="left", padx=(0, 4))
        ttk.Entry(row, textvariable=self.dmax_var, width=7).pack(side="left", padx=(0, 12))
        ttk.Label(row, text="Shells").pack(side="left", padx=(0, 4))
        ttk.Spinbox(row, textvariable=self.shells_var, from_=1, to=50, width=4).pack(side="left", padx=(0, 12))
        ttk.Button(row, text="Recalculate", style=accent, command=self.recalculate).pack(side="left")
        ttk.Button(row, text="Save CSV…", command=self._save_dialog).pack(side="left", padx=6)
        ttk.Button(row, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="left")
        self.message = ttk.Label(top, text="", foreground=theme.color("muted"), wraplength=1000, justify="left")
        self.message.pack(anchor="w", pady=(4, 0))

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=4, pady=4)
        left = ttk.Frame(body)
        bar = ttk.Frame(left)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Label(bar, text="Data sets: click a row to switch it on or off").pack(side="left")
        ttk.Button(bar, text="Open PETS2 job(s)…", command=app.open_pets_dialog).pack(side="right")
        ttk.Button(bar, text="None", command=lambda: self._set_all(False)).pack(side="right", padx=4)
        ttk.Button(bar, text="All", command=lambda: self._set_all(True)).pack(side="right")
        cols = ("use", "set", "refl", "unique", "compl", "only", "laue", "dmax")
        heads = ("", "Data set", "Reflections", "Unique", "Compl. alone", "Only here", "Laue (PETS2)", "d*max")
        self.set_tree = self._table(left, cols, heads, (26, 150, 70, 55, 80, 65, 80, 50), height=12, fill="both")
        self.set_tree.column("use", anchor="center")
        self.set_tree.bind("<Button-1>", self._row_clicked)
        body.add(left, weight=2)

        right = ttk.Frame(body)
        cols = ("shell", "dstar", "d", "nobs", "nall", "nthr", "compl", "rdnd", "ios")
        heads = ("Shell", "d* range (1/Å)", "d range (Å)", "Nobs", "Nall", "Nthr", "Compl.", "Redund.", "<I/σ>")
        self.shell_tree = self._table(right, cols, heads, (40, 90, 90, 45, 45, 45, 55, 55, 50), height=11)
        self.figure = Figure(figsize=(6, 3.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(4, 0))
        body.add(right, weight=3)

        self.fill_list()
        if self.chosen():
            self.recalculate()
        else:
            self.say("Load PETS2 jobs (PETS2 menu) and press Recalculate.", error=False)

    @staticmethod
    def _table(parent, cols, heads, widths, height, fill="x") -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.pack(fill=fill, expand=fill == "both", pady=(0, 4))
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=height, selectmode="none")
        for c, h, w in zip(cols, heads, widths):
            tree.heading(c, text=h)
            tree.column(c, width=w, minwidth=20, anchor="w" if c in ("set", "dstar", "d") else "e")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        return tree

    # ------------------------------------------------------------------ data sets
    def jobs(self) -> List[int]:
        return [b for b, ds in sorted(self.app.session.datasets.items()) if ds.meta.source_format == "pets2"]

    def _has_cif(self, bid: int) -> bool:
        return ptsio.kinematic_cif_pets(self.app.session.datasets[bid].meta.origin) is not None

    def fill_list(self) -> None:
        old = self.checks
        self.checks = {}
        self.set_tree.delete(*self.set_tree.get_children())
        for bid in self.jobs():
            ds = self.app.session.datasets[bid]
            cif = ptsio.kinematic_cif_pets(ds.meta.origin)
            var = old.get(bid) or tk.BooleanVar(value=cif is not None)
            if cif is None:
                var.set(False)
            var.trace_add("write", lambda *_, b=bid: self._update_row(b))
            self.checks[bid] = var
            name = Path(ds.meta.origin).stem
            note = "no cif_pets yet" if cif is None else ("only _dyn.cif_pets" if cif.stem.endswith("_dyn") else "")
            s = ds.meta.info.get("settings", {})
            dmax = s.get("dstarmax")
            self.set_tree.insert("", "end", iid=str(bid), values=(
                "", name, note, "", "", "", ds.meta.info.get("laue") or "",
                f"{dmax:.2f}" if isinstance(dmax, float) else ""))
            self._update_row(bid)

    def _update_row(self, bid: int) -> None:
        if self.set_tree.exists(str(bid)):
            self.set_tree.set(str(bid), "use", "☑" if self.checks[bid].get() else "☐")

    def _row_clicked(self, event) -> None:
        iid = self.set_tree.identify_row(event.y)
        if iid and int(iid) in self.checks:
            self.toggle(int(iid))

    def toggle(self, bid: int) -> None:
        if not self._has_cif(bid):
            self.say(f"{self.set_tree.set(str(bid), 'set')}: no cif_pets yet (finalize the integration in PETS2).",
                     error=True)
            return
        self.checks[bid].set(not self.checks[bid].get())

    def chosen(self) -> List[int]:
        return [b for b, v in self.checks.items() if v.get()]

    def set_chosen(self, blocks) -> None:
        wanted = set(blocks)
        for b, v in self.checks.items():
            v.set(b in wanted and self._has_cif(b))

    def _set_all(self, value: bool) -> None:
        for b, v in self.checks.items():
            v.set(value and self._has_cif(b))

    # ------------------------------------------------------------------ calculation
    def calc_options(self):
        laue = self._labels.get(self.laue_var.get())
        centering = None if self.centering_var.get() == FROM_JOB else self.centering_var.get()
        text = self.dmax_var.get().strip()
        dmax = float(text) if text else None
        if dmax is not None and not dmax > 0:
            raise ValueError("d*max must be positive (or empty: from the PETS2 jobs)")
        shells = int(float(self.shells_var.get()))
        if not 1 <= shells <= 100:
            raise ValueError("between 1 and 100 shells")
        return laue, centering, dmax, shells, self.spacing_var.get()

    def recalculate(self) -> bool:
        blocks = self.chosen()
        if not blocks:
            self.say("Choose at least one data set.", error=True)
            return False
        try:
            options = self.calc_options()
        except ValueError as exc:
            self.say(str(exc), error=True)
            return False
        paths = [Path(self.app.session.datasets[b].meta.origin) for b in blocks]
        cache = self._cache

        def work():
            sets = []
            for p in paths:
                cif = ptsio.kinematic_cif_pets(p)
                key = (str(cif), cif.stat().st_mtime if cif else 0.0)
                if key not in cache:
                    cache[key] = read_pets_reflections(p)
                sets.append(cache[key])
            return combined_completeness(sets, *options)

        def failed(exc: Exception):
            self.say(str(exc), error=True)

        if not self.app.runner.run(f"Completeness of {len(paths)} PETS2 job(s)", work,
                                   lambda r: self.winfo_exists() and self.show(r), failed):
            self.say("Busy: wait for the running task to finish.", error=True)
            return False
        self.say("Reading the cif_pets files…", error=False)
        return True

    def show(self, res: CompletenessResult) -> None:
        self.result = res
        self.shell_tree.delete(*self.shell_tree.get_children())
        for r in res.shells.itertuples():
            d_low = "∞" if r.d_low == float("inf") else f"{r.d_low:.2f}"
            self.shell_tree.insert("", "end", values=(
                r.shell, f"{r.dstar_low:.2f} – {r.dstar_high:.2f}", f"{d_low} – {r.d_high:.2f}", r.n_obs, r.n_unique,
                r.n_possible, f"{r.completeness:.3f}", f"{r.redundancy:.2f}", f"{r.mean_i_over_sigma:.2f}"))
        by_name = {r["data set"]: r for r in res.summary.to_dict("records")}
        for iid in self.set_tree.get_children():
            r = by_name.get(self.set_tree.set(iid, "set"))
            values = ("", "", "", "") if r is None else (r["reflections"], r["unique"], f"{r['completeness']:.3f}",
                                                         r["only here"])
            for col, v in zip(("refl", "unique", "compl", "only"), values):
                self.set_tree.set(iid, col, v)
        self._draw()
        cell = " ".join(f"{v:.3f}" for v in res.cell[:3]) + " " + " ".join(f"{v:.1f}" for v in res.cell[3:])
        text = (f"Combined completeness {res.completeness:.3f} ({len(res.summary)} data set(s)) up to d* = "
                f"{res.dstar_max:.2f} 1/Å; Laue class {res.laue}, lattice {res.centering}, cell {cell}.")
        self.say(text + "".join(f"\n{n}" for n in res.notes), error=False)

    def _draw(self) -> None:
        if self.result is None:
            return
        shells = self.result.shells.iloc[:-1]
        single = {k: v.iloc[:-1]["completeness"] for k, v in self.result.single.items()} if len(self.result.single) > 1 else {}
        completeness_figure(shells["dstar_high"], shells["completeness"], single, theme=theme.current(),
                            figure=self.figure)
        self.canvas.draw_idle()

    def save_csv(self, path) -> Path:
        if self.result is None:
            raise ValueError("nothing calculated yet")
        table = self.result.shells.copy()
        for label, single in self.result.single.items():
            table[f"completeness {label}"] = single["completeness"].to_numpy()
        path = Path(path)
        table.to_csv(path, index=False)
        return path

    def _save_dialog(self) -> None:
        if self.result is None:
            self.say("Recalculate first.", error=True)
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="completeness.csv")
        if path:
            self.say(f"Saved {self.save_csv(path)}", error=False)

    def say(self, text: str, error: bool = True) -> None:
        if self.winfo_exists():
            self.message.configure(text=text, foreground=theme.color("error" if error else "muted"))

    # ------------------------------------------------------------------ app hooks
    def on_session_changed(self) -> None:
        if set(self.checks) != set(self.jobs()):
            self.fill_list()

    def on_theme_changed(self) -> None:
        self._draw()
