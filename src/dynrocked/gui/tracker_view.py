"""Notebook tab that tracks the data reduction of a PETS2 job folder (dynrocked.ops.tracker, git underneath).

Snapshots keep the *.pts2 file, the cell list, the *.cml file and the PETS2 logs. The table lists every snapshot
with the total line of its statistics (Rint and CC1/2 included); a click on a row shows the whole statistics block
of that snapshot. The plot shows completeness and Rint(obs) over the snapshots. With
"Monitor" the tab checks the *.pts2 file(s) every N seconds and takes a snapshot whenever PETS2 saved the job.
git runs in the worker thread; the check itself is a cheap time-stamp comparison in the UI thread.
"""
from __future__ import annotations

import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, List, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..ops import tracker as tr
from ..plotting.pets import tracker_figure
from . import theme

if TYPE_CHECKING:
    from .app import App

DEFAULT_INTERVAL = 60                 # seconds between two checks of the *.pts2 time stamps
MIN_INTERVAL = 5


class TrackerTab(ttk.Frame):
    kind = "tracker"

    def __init__(self, parent: ttk.Notebook, app: "App", folder=None):
        super().__init__(parent)
        self.app = app
        self.title = "Tracker"
        self.repo: Optional[tr.Repo] = None
        self.snapshots: List[tr.Snapshot] = []
        self.watcher: Optional[tr.PtsWatcher] = None
        self._after: Optional[str] = None
        self.last_check: Optional[float] = None
        self.last_auto: Optional[str] = None
        self.settle = 5.0                                     # seconds a saved *.pts2 must stay unchanged

        self.folder_var, self.note_var = tk.StringVar(), tk.StringVar()
        self.cif_var, self.monitor_var = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.interval_var = tk.StringVar(value=str(DEFAULT_INTERVAL))
        accent = "Accent.TButton" if theme.has_sv_ttk() else ""

        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=(8, 0))
        row = ttk.Frame(top)
        row.pack(fill="x")
        ttk.Label(row, text="PETS2 job folder").pack(side="left")
        entry = ttk.Entry(row, textvariable=self.folder_var)
        entry.pack(side="left", fill="x", expand=True, padx=(4, 6))
        entry.bind("<Return>", lambda e: self.set_folder(self.folder_var.get()))
        ttk.Button(row, text="Browse…", command=self._browse).pack(side="left")
        ttk.Button(row, text="Use selected PETS2 job", command=self._use_selected).pack(side="left", padx=6)
        ttk.Button(row, text="Close tab", command=lambda: app.close_plot_tab(self)).pack(side="left")

        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Note").pack(side="left")
        note = ttk.Entry(row, textvariable=self.note_var, width=40)
        note.pack(side="left", padx=(4, 6))
        note.bind("<Return>", lambda e: self.take_snapshot())
        ttk.Button(row, text="Snapshot now", style=accent, command=self.take_snapshot).pack(side="left")
        ttk.Button(row, text="Pending changes", command=self.show_status).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Compare statistics", command=self.show_compare).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Current logfi", command=lambda: self.show_logfi("")).pack(side="left", padx=(6, 0))
        ttk.Checkbutton(row, text="Track *.cif_pets too (large)", variable=self.cif_var).pack(side="left", padx=(12, 0))

        row = ttk.Frame(top)
        row.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(row, text="Monitor: take a snapshot whenever PETS2 saves the *.pts2 file",
                        variable=self.monitor_var, command=self._monitor_toggled).pack(side="left")
        ttk.Label(row, text="check every").pack(side="left", padx=(10, 2))
        ttk.Spinbox(row, textvariable=self.interval_var, from_=MIN_INTERVAL, to=3600, increment=10,
                    width=6).pack(side="left")
        ttk.Label(row, text="s").pack(side="left", padx=(2, 0))
        self.monitor_label = ttk.Label(row, text="", foreground=theme.color("muted"))
        self.monitor_label.pack(side="left", padx=(12, 0))

        self.message = ttk.Label(top, text="Choose the folder of a PETS2 job (the folder with the *.pts2 file).",
                                 foreground=theme.color("muted"))
        self.message.pack(anchor="w", pady=(4, 0))

        body = self.body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=4, pady=4)
        left = ttk.Frame(body)
        cols = ("n", "date", "note", "est", "compl", "nobs", "nall", "nthr", "rint", "rall", "cc")
        heads = ("#", "Date", "Note", "Laue (est.)", "Compl.", "Nobs", "Nall", "Nthr", "Rint(obs)", "Rint(all)",
                 "CC1/2")
        widths = (32, 115, 120, 70, 50, 45, 45, 45, 62, 60, 50)
        frame = ttk.Frame(left)
        frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(frame, columns=cols, show="headings", selectmode="browse", height=8)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("date", "note") else "e", stretch=c == "note")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._row_selected)
        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=(4, 0))
        ttk.Button(buttons, text="Logfi of this snapshot", command=self._selected_logfi).pack(side="left")
        ttk.Button(buttons, text="Refresh", command=self.refresh).pack(side="left", padx=6)
        self.figure = Figure(figsize=(6, 2.6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(4, 0))
        body.add(left, weight=3)

        right = ttk.Frame(body)
        self.text = tk.Text(right, wrap="none", width=60, height=20, font="TkFixedFont", relief="flat", borderwidth=0,
                            padx=6, pady=4)
        ys = ttk.Scrollbar(right, orient="vertical", command=self.text.yview)
        xs = ttk.Scrollbar(right, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set, state="disabled")
        xs.pack(side="bottom", fill="x")
        self.text.pack(side="left", fill="both", expand=True)
        ys.pack(side="left", fill="y")
        body.add(right, weight=2)
        self.after(50, self._place_sash, 20)

        if not tr.git_available():
            self.say("git is not installed (or not on PATH): the tracker needs it (https://git-scm.com).", error=True)
        if folder:
            self.set_folder(folder)

    def _place_sash(self, tries: int) -> None:
        """Give the table and the plot 60 % of the width once the tab has its real size."""
        try:
            width = self.body.winfo_width()
            if width > 400:
                self.body.sashpos(0, int(width * 0.6))
            elif tries:
                self.after(50, self._place_sash, tries - 1)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ folder
    def _browse(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Folder of a PETS2 job")
        if path:
            self.set_folder(path)

    def _use_selected(self) -> None:
        bid = self.app.tree_view.selected_block()
        ds = self.app.session.datasets.get(bid) if bid is not None else None
        pets = [d for d in self.app.session.datasets.values() if d.meta.source_format == "pets2"]
        if ds is None or ds.meta.source_format != "pets2":
            ds = pets[-1] if pets else None
        if ds is None:
            self.say("No PETS2 job loaded: open one (PETS2 menu) or choose a folder.", error=True)
            return
        self.set_folder(Path(ds.meta.origin).parent)

    def set_folder(self, folder) -> bool:
        """Show the snapshots of `folder` (monitoring stops when the folder changes)."""
        folder = Path(str(folder).strip().strip('"')) if str(folder).strip() else None
        if folder is not None and folder.is_file():
            folder = folder.parent                              # a *.pts2 file was given
        if folder is None or not folder.is_dir():
            self.say(f"Not a folder: {folder}", error=True)
            return False
        if self.repo is not None and Path(folder).resolve() != self.repo.root:
            self.stop_monitor()
        self.repo = tr.Repo(folder)
        self.folder_var.set(str(self.repo.root))
        self.title_changed(folder)
        if not tr.pts_mtimes(folder):
            self.say("No *.pts2 file in this folder: choose the folder of a PETS2 job.", error=True)
        self.refresh()
        return True

    def title_changed(self, folder) -> None:
        try:
            self.app.notebook.tab(self, text=f"Tracker: {Path(folder).name}")
        except Exception:
            pass

    # ------------------------------------------------------------------ git work (worker thread)
    def _run(self, label: str, work, done, quiet: bool = False) -> bool:
        if self.repo is None:
            self.say("Choose the folder of a PETS2 job first.", error=True)
            return False

        def failed(exc: Exception):
            self.say(str(exc), error=True)

        if not self.app.runner.run(label, work, lambda r: self.winfo_exists() and done(r), failed):
            if not quiet:
                self.say("Busy: wait for the running task to finish.", error=True)
            return False
        return True

    def refresh(self) -> bool:
        repo = self.repo
        return self._run("Reading snapshots", lambda: tr.history(repo) if repo.exists else [], self._show_history,
                         quiet=True)

    def take_snapshot(self, note: Optional[str] = None, quiet: bool = False) -> bool:
        repo, cif = self.repo, self.cif_var.get()
        text = self.note_var.get().strip() if note is None else note

        def work():
            res = tr.snapshot(repo, text, track_cif_pets=cif)
            return res, tr.history(repo)

        def done(result):
            res, snaps = result
            if note is None and res.committed:
                self.note_var.set("")
            self._show_history(snaps)
            self.show_text(res.text())
            self.say(f"Snapshot {res.number} taken." if res.committed else res.text().splitlines()[0],
                     error=False)
            if res.committed and note is not None:
                self.last_auto = f"#{res.number} at {datetime.now():%H:%M}"
                self._monitor_status()

        return self._run("Snapshot of the PETS2 job", work, done, quiet=quiet)

    def show_status(self) -> bool:
        repo, cif = self.repo, self.cif_var.get()
        return self._run("Pending changes", lambda: tr.snapshot(repo, dry=True, track_cif_pets=cif),
                         lambda res: (self.show_text(res.text().replace("Committed", "")),
                                      self.say(f"{len(res.changes.splitlines())} pending change(s)"
                                               if res.changes else "No pending changes.", error=False)))

    def show_compare(self) -> bool:
        repo = self.repo
        return self._run("Comparing snapshots", lambda: tr.compare(repo),
                         lambda cmp: (self.show_text(cmp.text), self.text.see("end")))

    def show_logfi(self, rev: str) -> bool:
        repo = self.repo
        return self._run("Reading logfi", lambda: tr.show_log(repo, rev), self.show_text)

    def _selected_logfi(self) -> None:
        sel = self.tree.selection()
        if not sel:
            self.say("Select a snapshot in the table.", error=True)
            return
        self.show_logfi(sel[0])

    # ------------------------------------------------------------------ display
    def _show_history(self, snaps: List[tr.Snapshot]) -> None:
        self.snapshots = snaps
        self.tree.delete(*self.tree.get_children())
        fmt = lambda v, spec: "" if v is None else format(v, spec)
        values = []
        for s in reversed(snaps):                                  # newest first
            v = s.values()
            values.append(v)
            self.tree.insert("", "end", iid=str(s.number), values=(
                s.number, s.date, tr.note_of(s.subject), s.estimated, fmt(v["completeness"], ".3g"),
                fmt(v["Nobs"], ".0f"), fmt(v["Nall"], ".0f"), fmt(v["Nthr"], ".0f"), fmt(v["Rint_obs"], ".2f"),
                fmt(v["Rint_all"], ".2f"), fmt(v["CC12"], ".2f")))
        nums = [s.number for s in snaps]
        stats = [s.values() for s in snaps]
        tracker_figure(nums, [v["completeness"] for v in stats], [v["Rint_obs"] for v in stats],
                       theme=theme.current(), figure=self.figure)
        self.canvas.draw_idle()
        if self.repo is not None and not snaps:
            self.say("No snapshots yet: 'Snapshot now' creates the first one (and the repository "
                     f"{tr.GIT_SUBDIR} in the job folder).", error=False)
        elif snaps and not self.message.cget("text").startswith("Snapshot"):
            self.say(f"{len(snaps)} snapshot(s) in {self.repo.git_dir}", error=False)

    def _row_selected(self, _event=None) -> bool:
        """Commit message at once, then the whole statistics block(s) of the snapshot's *.logfi (read with git)."""
        sel = self.tree.selection()
        snap = next((s for s in self.snapshots if str(s.number) == (sel[0] if sel else "")), None)
        if snap is None:
            return False
        subject, _, rest = snap.body.partition("\n")
        head = f"#{snap.number}  {snap.hash[:8]}  {snap.date}\n{subject}"
        self.show_text(f"{head}\n{rest}")
        repo = self.repo

        def done(stats: str) -> None:
            current = self.tree.selection()
            if current and current[0] == str(snap.number):          # still the selected row
                self.show_text(f"{head}\n\n{stats}\n\n{rest.strip()}")

        return self._run("Reading statistics", lambda: tr.stats_text(repo, snap.hash), done, quiet=True)

    def show_text(self, text: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.configure(state="disabled")

    def say(self, text: str, error: bool = True) -> None:
        if self.winfo_exists():
            self.message.configure(text=text, foreground=theme.color("error" if error else "muted"))

    # ------------------------------------------------------------------ monitoring
    def interval(self) -> int:
        try:
            return max(MIN_INTERVAL, int(float(self.interval_var.get())))
        except ValueError:
            return DEFAULT_INTERVAL

    def _monitor_toggled(self) -> None:
        if self.monitor_var.get():
            self.start_monitor()
        else:
            self.stop_monitor()

    def start_monitor(self) -> bool:
        if self.repo is None:
            self.monitor_var.set(False)
            self.say("Choose the folder of a PETS2 job first.", error=True)
            return False
        self.watcher = tr.PtsWatcher(self.repo.root, settle=self.settle)
        self.monitor_var.set(True)
        self.started = datetime.now()
        self.take_snapshot(note="monitoring started", quiet=True)         # commits only if something changed
        self._schedule()
        self._monitor_status()
        return True

    def stop_monitor(self) -> None:
        if self._after is not None:
            try:
                self.after_cancel(self._after)
            except tk.TclError:
                pass
        self._after, self.watcher = None, None
        self.monitor_var.set(False)
        if self.winfo_exists():
            self.monitor_label.configure(text="")

    def _schedule(self) -> None:
        self._after = self.after(self.interval() * 1000, self.tick)

    def tick(self, now: Optional[float] = None) -> List[str]:
        """One check of the *.pts2 time stamps; a snapshot when one was saved. Returns the changed file names."""
        self._after = None
        if self.watcher is None:
            return []
        self.last_check = time.time() if now is None else now
        changed = self.watcher.check(self.last_check)
        if changed and not self.take_snapshot(note=f"auto: {', '.join(changed)} saved", quiet=True):
            for name in changed:                                 # busy: try again at the next check
                self.watcher.seen[name] = -1.0
        self._monitor_status()
        self._schedule()
        return changed

    def _monitor_status(self) -> None:
        if self.watcher is None:
            return
        parts = [f"monitoring {', '.join(sorted(self.watcher.seen)) or 'no *.pts2 yet'}"]
        if self.last_check:
            parts.append(f"last check {datetime.fromtimestamp(self.last_check):%H:%M:%S}")
        if self.last_auto:
            parts.append(f"last automatic snapshot {self.last_auto}")
        self.monitor_label.configure(text="  ·  ".join(parts))

    # ------------------------------------------------------------------ app hooks
    def on_theme_changed(self) -> None:
        self._show_history(self.snapshots)

    def on_session_changed(self) -> None:
        pass

    def destroy(self) -> None:
        self.stop_monitor()
        super().destroy()
