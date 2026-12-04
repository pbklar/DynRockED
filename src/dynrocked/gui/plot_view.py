"""Notebook tab with a plot (frames, reflections or reflection profile) and its controls.

The figures come from dynrocked.plotting (the same builders the command line uses); this class only holds
the controls, the list of series drawn so far and the matplotlib canvas.
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import TYPE_CHECKING, List, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..ops.plotdata import (R_FACTOR, PlotError, Series, column_label, frame_columns, frame_series,
                            most_measured_hkl, next_hkl, parse_hkl, profile_series, reflection_columns,
                            reflection_series)
from ..plotting import series_figure
from . import theme

if TYPE_CHECKING:
    from .app import App

KINDS = {"frames": ("Frames", "zone_id", "scale"), "reflections": ("Reflections", "Fo", "Fc"),
         "profile": ("Profile", "Sg", "Io")}
ALL_BLOCKS = "all blocks"


@dataclass(frozen=True)
class Spec:
    """One series: enough to recompute it whenever the data or the theme changes."""
    bid: int
    x: str
    y: str
    where: str = ""
    bin: int = 1
    hkl: Optional[Tuple[int, int, int]] = None
    zone: Optional[int] = None


class PlotTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "App", kind: str, block: Optional[int] = None):
        super().__init__(parent)
        self.app, self.kind = app, kind
        self.specs: List[Spec] = []
        self._skipped: List[str] = []
        self._ids: List[Optional[int]] = []
        self.title = KINDS[kind][0]

        self.block_var, self.x_var, self.y_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.where_var, self.bin_var = tk.StringVar(), tk.StringVar(value="1")
        self.hkl_var, self.zone_var = tk.StringVar(), tk.StringVar()
        self.logx_var, self.logy_var = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.calc_var = tk.BooleanVar(value=True)            # profile: draw Icalc next to the chosen column
        self._vars = [self.block_var, self.x_var, self.y_var, self.where_var, self.bin_var, self.hkl_var,
                      self.zone_var, self.logx_var, self.logy_var, self.calc_var]

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=(8, 0))
        row = ttk.Frame(controls)
        row.pack(fill="x")
        ttk.Label(row, text="Block").pack(side="left")
        self.block_box = ttk.Combobox(row, textvariable=self.block_var, state="readonly", width=24)
        self.block_box.pack(side="left", padx=(4, 10))
        ttk.Label(row, text="X").pack(side="left")
        self.x_box = ttk.Combobox(row, textvariable=self.x_var, state="readonly", width=13)
        self.x_box.pack(side="left", padx=(4, 10))
        ttk.Label(row, text="Y").pack(side="left")
        self.y_box = ttk.Combobox(row, textvariable=self.y_var, state="readonly", width=13)
        self.y_box.pack(side="left", padx=(4, 10))
        ttk.Button(row, text="Plot", style="Accent.TButton" if theme.has_sv_ttk() else "",
                   command=lambda: self.plot(add=False)).pack(side="left")
        ttk.Button(row, text="Add series", command=lambda: self.plot(add=True)).pack(side="left", padx=6)
        ttk.Button(row, text="Clear", command=self.clear).pack(side="left")

        row2 = ttk.Frame(controls)
        row2.pack(fill="x", pady=(6, 0))
        ttk.Button(row2, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="right")
        if kind == "reflections":
            ttk.Label(row2, text="Filter").pack(side="left")
            where = ttk.Entry(row2, textvariable=self.where_var, width=30)
            where.pack(side="left", padx=(4, 10))
            where.bind("<Return>", lambda e: self.plot(add=False))
            ttk.Label(row2, text="Bin").pack(side="left")
            ttk.Spinbox(row2, textvariable=self.bin_var, from_=1, to=100000, width=7).pack(side="left", padx=(4, 10))
        elif kind == "profile":
            ttk.Label(row2, text="hkl").pack(side="left")
            hkl = ttk.Entry(row2, textvariable=self.hkl_var, width=12)
            hkl.pack(side="left", padx=(4, 4))
            hkl.bind("<Return>", lambda e: self.plot(add=False))
            ttk.Button(row2, text="Next hkl", command=self.step_hkl).pack(side="left", padx=(0, 10))
            ttk.Label(row2, text="Frame").pack(side="left")
            ttk.Entry(row2, textvariable=self.zone_var, width=6).pack(side="left", padx=(4, 10))
            ttk.Checkbutton(row2, text="With Icalc", variable=self.calc_var,
                            command=lambda: self.plot(add=False)).pack(side="left", padx=(0, 8))
        for text, var in (("Log x", self.logx_var), ("Log y", self.logy_var)):
            ttk.Checkbutton(row2, text=text, variable=var, command=self.redraw).pack(side="left", padx=(0, 8))
        self.message = ttk.Label(controls, text="", foreground=theme.color("muted"))
        self.message.pack(anchor="w", pady=(4, 0))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.figure = Figure(figsize=(7, 4.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=body)
        self.toolbar = NavigationToolbar2Tk(self.canvas, body, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.block_box.bind("<<ComboboxSelected>>", lambda e: self._fill_columns())
        self.refresh_blocks(select=block)
        if self.app.session.datasets:
            self.plot(add=False)
        else:
            self.redraw()

    # ------------------------------------------------------------------ controls
    def _fits(self, ds) -> bool:
        """Can this tab plot the block? Profiles only come from PETS2 .rprof* files and simulated rocking curves."""
        if self.kind == "profile":
            return ds.has_profiles
        return (ds.frames if self.kind == "frames" else ds.reflections) is not None

    def refresh_blocks(self, select: Optional[int] = None) -> None:
        sessions = [(bid, ds) for bid, ds in sorted(self.app.session.datasets.items()) if self._fits(ds)]
        labels = [f"{ds.label()}" for _, ds in sessions]
        self._ids = [bid for bid, _ in sessions]
        if len(sessions) > 1 and self.kind != "profile":
            labels.append(ALL_BLOCKS)
            self._ids.append(None)
        keep = self.block_var.get()
        self.block_box.configure(values=labels)
        if select is not None and select in self._ids:
            self.block_var.set(labels[self._ids.index(select)])
        elif keep not in labels:
            self.block_var.set(labels[0] if labels else "")
        self._fill_columns()

    def _selected_ids(self) -> List[int]:
        labels = list(self.block_box.cget("values"))
        if self.block_var.get() not in labels:
            return []
        bid = self._ids[labels.index(self.block_var.get())]
        return sorted(self.app.session.datasets) if bid is None else [bid]

    def _fill_columns(self) -> None:
        ids = self._selected_ids()
        ds = self.app.session.datasets.get(ids[0]) if ids else None
        if ds is None:
            self.x_box.configure(values=[])
            self.y_box.configure(values=[])
            return
        _, dx, dy = KINDS[self.kind]
        if self.kind == "profile" and ds.reflections is not None and "Io" not in ds.reflections:
            dy = "Ic"                                      # simulated rocking curves: calculated intensities only
        if self.kind == "frames" and ds.meta.source_format == "pets2":
            dy = "alpha"
        g = ds.meta.geometry                         # zone_id is shown as (Virtual) Frame ID
        fmt = ds.meta.source_format
        dx, dy = column_label(dx, g, fmt), column_label(dy, g, fmt)
        cols = [column_label(c, g, fmt) for c in (frame_columns(ds) if self.kind == "frames" else reflection_columns(ds))]
        ycols = list(cols)
        if self.kind == "reflections" and {"Fo", "Fc"} <= set(cols):
            ycols.append(R_FACTOR)
        self.x_box.configure(values=cols)
        self.y_box.configure(values=ycols)
        for var, wanted, options in ((self.x_var, dx, cols), (self.y_var, dy, ycols)):
            if var.get() not in options:
                var.set(wanted if wanted in options else (options[min(1, len(options) - 1)] if options else ""))
        if self.kind == "profile" and not self.hkl_var.get():
            hkl = most_measured_hkl(ds)
            if hkl:
                self.hkl_var.set(" ".join(map(str, hkl)))

    def _read_specs(self) -> List[Spec]:
        ids = self._selected_ids()
        if not ids:
            raise PlotError("no data loaded")
        x, y = self.x_var.get(), self.y_var.get()
        if not x or not y:
            raise PlotError("choose the X and Y columns")
        if self.kind == "reflections":
            try:
                nbin = int(self.bin_var.get())
            except ValueError:
                raise PlotError("bin must be a whole number") from None
            return [Spec(bid, x, y, where=self.where_var.get(), bin=nbin) for bid in ids]
        if self.kind == "profile":
            zone = None
            if self.zone_var.get().strip():
                try:
                    zone = int(self.zone_var.get())
                except ValueError:
                    raise PlotError("frame must be a whole number") from None
            hkl = parse_hkl(self.hkl_var.get())
            specs = [Spec(bid, x, y, hkl=hkl, zone=zone) for bid in ids]
            if self.calc_var.get() and y != "Ic":
                specs += [Spec(bid, x, "Ic", hkl=hkl, zone=zone) for bid in ids
                          if "Ic" in self.app.session.datasets[bid].reflections]
            return specs
        return [Spec(bid, x, y) for bid in ids]

    def step_hkl(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        ds = self.app.session.datasets[ids[0]]
        try:
            current = parse_hkl(self.hkl_var.get())
        except PlotError:
            current = None
        zone = int(self.zone_var.get()) if self.zone_var.get().strip().isdigit() else None
        nxt = next_hkl(ds, current, zone)
        if nxt is None:
            self._say("no reflections" + (f" on frame {zone}" if zone else ""), error=True)
            return
        self.hkl_var.set(" ".join(map(str, nxt)))
        self.plot(add=False)

    # ------------------------------------------------------------------ drawing
    def plot(self, add: bool) -> None:
        self._skipped = []
        try:
            new = self._plottable(self._read_specs())       # fail before changing the list
        except PlotError as exc:
            self._say(str(exc), error=True)
            return
        self.specs = (self.specs + new) if add else new
        self.redraw()
        if self._skipped:
            self._say(self.message["text"] + f"  (skipped: {'; '.join(self._skipped)})")

    def clear(self) -> None:
        self.specs = []
        self.redraw()

    def _series(self, specs: List[Spec]) -> List[Series]:
        out = []
        for s in specs:
            ds = self.app.session.datasets.get(s.bid)
            if ds is None:
                continue
            if self.kind == "frames":
                out.append(frame_series(ds, s.x, s.y))
            elif self.kind == "reflections":
                out.append(reflection_series(ds, s.x, s.y, s.where, s.bin))
            else:
                out.append(profile_series(ds, s.hkl, s.x, s.y, s.zone))
        return out

    def _plottable(self, specs: List[Spec]) -> List[Spec]:
        """Specs that work; with several blocks selected, blocks lacking the data are left out (and named)."""
        good, skipped = [], []
        for s in specs:
            try:
                self._series([s])
                good.append(s)
            except PlotError as exc:
                if len(specs) == 1:
                    raise
                skipped.append(str(exc))
        if not good:
            raise PlotError(skipped[0])
        self._skipped = skipped
        return good

    def redraw(self) -> None:
        series: List[Series] = []
        try:
            series = self._series(self.specs)
        except PlotError as exc:                     # data changed underneath (e.g. column vanished)
            self.specs = []
            self._say(str(exc), error=True)
        if series:
            series_figure(series, theme=theme.current(), logx=self.logx_var.get(), logy=self.logy_var.get(),
                          figure=self.figure)
            self._say("; ".join(s.description() for s in series))
        else:
            self._empty()
        self.canvas.draw_idle()

    def _empty(self) -> None:
        from ..plotting.style import look
        lk = look(theme.current())
        self.figure.clear()
        self.figure.set_facecolor(lk.surface)
        self.figure.text(0.5, 0.5, "Choose columns and press Plot", ha="center", va="center", color=lk.ink2)

    def _say(self, text: str, error: bool = False) -> None:
        self.message.configure(text=text, foreground=theme.color("error" if error else "muted"))

    # ------------------------------------------------------------------ session / theme
    def on_session_changed(self) -> None:
        self.specs = [s for s in self.specs if s.bid in self.app.session.datasets]
        self.refresh_blocks()
        self.redraw()

    def on_theme_changed(self) -> None:
        self.message.configure(foreground=theme.color("muted"))
        self.redraw()

    def destroy(self) -> None:
        super().destroy()
        self.figure = self.canvas = self.toolbar = None
        self._vars.clear()                           # free the Tcl variables here, in the GUI thread
        for name in ("block_var", "x_var", "y_var", "where_var", "bin_var", "hkl_var", "zone_var",
                     "logx_var", "logy_var"):
            setattr(self, name, None)
