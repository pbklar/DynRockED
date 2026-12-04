"""Main window: session tree | overview + log, menus generated from the tool registry."""
from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, List, Optional, Sequence, Tuple

from .. import __version__
from ..core.session import Session
from ..ops.status import FOUND, MISSING, describe
from ..tools import REGISTRY, ParamError, ToolError, ToolResult, ToolSpec, discover
from . import theme
from .logpane import LogPane, TkLogHandler
from .session_tree import SessionTree
from .settings import Settings
from .tasks import TaskRunner
from .tool_dialog import ToolDialog
from .uiqueue import UiQueue

log = logging.getLogger("dynrocked.gui")

WELCOME = ("DynRockED\n\nOpen a JANA job (any of its files, e.g. Job.m40), a PETS2 job (*.pts2), reflection profiles\n"
           "(*.rprofall, *.rprofstr) or a *.cif_pets file (File ▸ Open, Ctrl+O). File ▸ Open PETS2 jobs in folder\n"
           "loads every *.pts2 in a folder and its subfolders.\n"
           "A frame plot and a reflection plot open with a JANA job; the JANA tools work on the loaded job and find\n"
           "its other files (m42, m50, m83, cif ...) themselves. Right-click a block for the tools that fit it.\n"
           "All tools are in the Tools menu; each form shows the equivalent command line. The Physics tab holds\n"
           "calculators that need no data.")


class App(tk.Tk):
    def __init__(self, files: Sequence[str] = (), session: Session | None = None,
                 settings_path: Path | None = None, interactive: bool = True):
        theme.enable_dpi_awareness()
        super().__init__()
        self.interactive = interactive               # False: no message boxes (tests, scripts)
        self.session = session or Session()
        self.settings = Settings.load(settings_path)
        self.title("DynRockED")
        try:                                                # window / taskbar icon
            self._icon = tk.PhotoImage(file=str(Path(__file__).with_name("assets") / "logo.png"))
            self.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        self.geometry(self.settings.geometry or "1180x760")
        self.minsize(820, 520)
        self.theme_name = theme.apply_theme(self, self.settings.theme)

        self.ui = UiQueue(self)
        self.runner = TaskRunner(self.ui, on_state=self._runner_state)
        self._busy_listeners: List[Callable[[bool, str], None]] = []
        discover()

        self._build_layout()
        self._build_menu()
        self._log_handler = TkLogHandler(self.ui, self.log_pane)
        logging.getLogger("dynrocked").addHandler(self._log_handler)
        if logging.getLogger("dynrocked").level in (logging.NOTSET, logging.WARNING):
            logging.getLogger("dynrocked").setLevel(logging.INFO)
        self.session.subscribe(self._session_event)

        self.bind_all("<Control-o>", lambda e: self.open_dialog())
        self.bind_all("<Control-q>", lambda e: self.quit_app())
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        log.info("DynRockED %s ready (theme: %s)", __version__, self.theme_name)
        if files:
            self.open_paths(files)

    # ------------------------------------------------------------------ layout
    def _build_layout(self) -> None:
        outer = ttk.PanedWindow(self, orient="horizontal")
        outer.pack(fill="both", expand=True)
        self.tree_view = SessionTree(outer, self.session, self._block_selected, self._block_context_menu)
        outer.add(self.tree_view, weight=0)

        right = ttk.PanedWindow(outer, orient="vertical")
        outer.add(right, weight=1)
        self.notebook = ttk.Notebook(right)
        overview = ttk.Frame(self.notebook)
        self.overview = tk.Text(overview, wrap="char", relief="flat", borderwidth=0, state="disabled",
                                font="TkFixedFont", padx=12, pady=10)
        self.overview.pack(fill="both", expand=True)
        self.notebook.add(overview, text="Overview")
        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed, add="+")
        self.physics_tab = None
        try:
            from .physics_view import PhysicsTab           # needs matplotlib
            self.physics_tab = PhysicsTab(self.notebook, self)
            self.notebook.add(self.physics_tab, text="Physics")
        except ImportError as exc:
            log.warning("Physics tab not available (needs matplotlib): %s", exc)
        self.plot_tabs: list = []
        self.notebook.bind("<Button-2>", self._tab_click)
        right.add(self.notebook, weight=3)
        self.log_pane = LogPane(right)
        right.add(self.log_pane, weight=1)
        self._outer = outer
        self.after(30, self._place_sash)

        bar = ttk.Frame(self)
        bar.pack(fill="x", side="bottom", before=outer)
        self.status = tk.StringVar(value="Ready")
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=8, pady=3)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=140)
        self._show_overview(None)

    def _place_sash(self, tries: int = 40) -> None:
        """Give the session tree 300 px once the window has its real size (not possible before)."""
        if self._outer.winfo_width() > 400:
            self._outer.sashpos(0, 300)
        elif tries:
            self.after(30, self._place_sash, tries - 1)

    # ------------------------------------------------------------------ menus
    def _build_menu(self) -> None:
        bar = tk.Menu(self)
        self.config(menu=bar)

        self.file_menu = tk.Menu(bar, tearoff=False)
        self.file_menu.add_command(label="Open job or file…", accelerator="Ctrl+O", command=self.open_dialog)
        self.file_menu.add_command(label="Open folder with a JANA job…", command=self.open_folder_dialog)
        self.file_menu.add_command(label="Open PETS2 job(s)…", command=self.open_pets_dialog)
        self.file_menu.add_command(label="Open PETS2 jobs in folder (with subfolders)…", command=self.open_pets_folder_dialog)
        self.recent_menu = tk.Menu(self.file_menu, tearoff=False)
        self.file_menu.add_cascade(label="Open recent", menu=self.recent_menu)
        self.file_menu.add_separator()
        self.file_menu.add_command(label="Exit", accelerator="Ctrl+Q", command=self.quit_app)
        bar.add_cascade(label="File", menu=self.file_menu)
        self._fill_recent()

        self.pets_menu = tk.Menu(bar, tearoff=False)
        self.pets_menu.add_command(label="Open PETS2 job(s)…", command=self.open_pets_dialog)
        self.pets_menu.add_command(label="Open PETS2 jobs in folder (with subfolders)…",
                                   command=self.open_pets_folder_dialog)
        self.pets_menu.add_separator()
        self.pets_menu.add_command(label="Completeness of the loaded PETS2 jobs…", command=lambda: self.open_completeness())
        self.pets_menu.add_command(label="Track data reduction…", command=lambda: self.open_tracker())
        self.pets_menu.add_command(label="Orientations of crystals (a*, b*, c*)", command=lambda: self.open_orientations())
        self.pets_menu.add_separator()
        for spec in REGISTRY.all():
            if spec.gui and "pets2" in spec.formats:
                self.pets_menu.add_command(label=f"{spec.title}…", command=lambda s=spec: self.open_tool(s))
        bar.add_cascade(label="PETS2", menu=self.pets_menu)

        self.tools_menu = tk.Menu(bar, tearoff=False)
        self._tool_entries: List[Tuple[tk.Menu, int, ToolSpec]] = []
        for category, specs in REGISTRY.by_category().items():
            specs = [s for s in specs if s.gui]              # e.g. the physics tools live in the Physics tab
            if not specs:
                continue
            sub = tk.Menu(self.tools_menu, tearoff=False)
            for spec in specs:
                sub.add_command(label=spec.title, command=lambda s=spec: self.open_tool(s))
                self._tool_entries.append((sub, sub.index("end"), spec))
            self.tools_menu.add_cascade(label=category, menu=sub)
        self.tools_menu.add_separator()
        self.tools_menu.add_command(label="Physics calculators (tab)", command=lambda: self.show_physics())
        bar.add_cascade(label="Tools", menu=self.tools_menu)

        self.plot_menu = tk.Menu(bar, tearoff=False)
        for kind, label in (("reflections", "New reflection plot"), ("frames", "New frame plot"),
                            ("profile", "New reflection profile (PETS2 profiles, simulated rocking curves)")):
            self.plot_menu.add_command(label=label, command=lambda k=kind: self.open_plot(k))
        self._plot_needs_data = list(range(self.plot_menu.index("end") + 1))
        self._profile_entry = self.plot_menu.index("end")
        self.plot_menu.add_command(label="Orientations of crystals (a*, b*, c*)", command=lambda: self.open_orientations())
        self._plot_needs_data.append(self.plot_menu.index("end"))
        self.plot_menu.add_separator()
        self.plot_menu.add_command(label="Rocking curves of a JANA job…", command=lambda: self.open_rocking())
        self.plot_menu.add_command(label="PETS2 distortions…", command=lambda: self.open_distortions())
        bar.add_cascade(label="Plot", menu=self.plot_menu)

        view = tk.Menu(bar, tearoff=False)
        self.theme_var = tk.StringVar(value=self.settings.theme)
        for label, value in (("Light theme", "light"), ("Dark theme", "dark")):
            view.add_radiobutton(label=label, value=value, variable=self.theme_var, command=self._theme_chosen,
                                 state="normal" if theme.has_sv_ttk() else "disabled")
        view.add_separator()
        self.auto_plots_var = tk.BooleanVar(value=self.settings.auto_plots)
        view.add_checkbutton(label="Open plots when a JANA job is loaded", variable=self.auto_plots_var,
                             command=lambda: setattr(self.settings, "auto_plots", self.auto_plots_var.get()))
        view.add_command(label="Clear log", command=self.log_pane.clear)
        bar.add_cascade(label="View", menu=view)

        helpm = tk.Menu(bar, tearoff=False)
        helpm.add_command(label="About DynRockED", command=self._about)
        bar.add_cascade(label="Help", menu=helpm)
        self._update_tool_states()

    def _fill_recent(self) -> None:
        self.recent_menu.delete(0, "end")
        for path in self.settings.recent:
            self.recent_menu.add_command(label=path, command=lambda p=path: self.open_paths([p]))
        if not self.settings.recent:
            self.recent_menu.add_command(label="(none)", state="disabled")

    def _update_tool_states(self) -> None:
        has_data = bool(self.session.datasets)
        for menu, index, spec in self._tool_entries:
            menu.entryconfigure(index, state="normal" if has_data or not spec.inputs else "disabled")
        for i in self._plot_needs_data:
            self.plot_menu.entryconfigure(i, state="normal" if has_data else "disabled")
        has_profiles = any(ds.has_profiles for ds in self.session.datasets.values())
        self.plot_menu.entryconfigure(self._profile_entry, state="normal" if has_profiles else "disabled")

    def block_tools(self, bid: int) -> List[ToolSpec]:
        """Tools offered in the right-click menu of a block: those made for its format."""
        fmt = self.session.datasets[bid].meta.source_format
        return [s for s in REGISTRY.all() if s.gui and fmt in s.formats]

    def _block_context_menu(self, menu: tk.Menu, bid: int) -> None:
        ds = self.session.datasets[bid]
        for spec in self.block_tools(bid):
            menu.add_command(label=f"{spec.title}…", command=lambda s=spec: self.open_tool(s, block=bid))
        if ds.meta.source_format == "pets2":
            menu.add_command(label="Show distortions", command=lambda: self.open_distortions(str(ds.meta.origin)))
            menu.add_command(label="Completeness of PETS2 jobs…", command=lambda: self.open_completeness())
            menu.add_command(label="Track data reduction…",
                             command=lambda: self.open_tracker(Path(ds.meta.origin).parent))
            files = [Path(f) for kind in ("cif_pets", "rprofstr", "rprofall")
                     for f in ds.meta.info.get("files", {}).get(kind, [])]
            if files:
                menu.add_separator()
            for f in files:
                menu.add_command(label=f"Open {f.name}", command=lambda f=f: self.open_paths([str(f)]))
        menu.add_separator()
        plots = []
        if ds.reflections is not None:
            plots.append(("reflections", "Plot reflections"))
        if ds.frames is not None:
            plots.append(("frames", "Plot images" if ds.meta.source_format == "pets2" else "Plot frames"))
        if ds.has_profiles:                     # only PETS2 profiles and simulated rocking curves are profiles
            plots.append(("profile", "Plot reflection profile"))
        for kind, label in plots:
            menu.add_command(label=label, command=lambda k=kind: self.open_plot(k, bid))
        menu.add_separator()
        menu.add_command(label="Duplicate block", command=lambda: self.session.copy(bid))
        menu.add_command(label="Remove block", command=lambda: self.session.remove(bid))

    def _theme_chosen(self) -> None:
        self.settings.theme = self.theme_var.get()
        self.theme_name = theme.apply_theme(self, self.settings.theme)
        self.log_pane.apply_colors()
        self._show_overview(self.tree_view.selected_block())
        self.tree_view.apply_layout()
        for tab in list(self.plot_tabs):
            tab.on_theme_changed()
        if self.physics_tab is not None:
            self.physics_tab.on_theme_changed()

    def _about(self) -> None:
        text = f"DynRockED {__version__}\nElectron-diffraction toolkit (successor of DynRock)\nTheme: {self.theme_name}"
        if self.interactive:
            messagebox.showinfo("About DynRockED", text, parent=self)
        log.info(text.replace("\n", " · "))

    # ------------------------------------------------------------------ opening data
    def open_dialog(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Open JANA job or PETS file",
            filetypes=[("JANA / PETS data", "*.m40 *.m42 *.m50 *.m80 *.m83 *.m90 *.m95 *.ref *.cif_pets *.pts2 *.pts "
                                            "*.rprofall *.rprofstr"),
                       ("JANA job", "*.m40 *.m42 *.m50 *.m80 *.m83 *.m90 *.m95 *.ref"),
                       ("PETS2 job", "*.pts2 *.pts"), ("Reflection profiles", "*.rprofall *.rprofstr"),
                       ("cif_pets", "*.cif_pets"), ("All files", "*.*")])
        if path:
            self.open_paths([path])

    def open_folder_dialog(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Open folder with a JANA job")
        if path:
            self.open_paths([path])

    def open_pets_dialog(self) -> None:
        paths = filedialog.askopenfilenames(parent=self, title="Open PETS2 job(s)",
                                            filetypes=[("PETS2 job", "*.pts2 *.pts"), ("All files", "*.*")])
        if paths:
            self.open_paths(list(paths))

    def open_pets_folder_dialog(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Folder with PETS2 jobs (subfolders are searched too)")
        if path:
            self.open_pets_folder(path)

    def open_pets_folder(self, folder) -> bool:
        """Load every *.pts2 file in `folder` and its subfolders as a PETS2 job."""
        from ..io.pts import find_pts_files
        try:
            found = find_pts_files(folder)
        except FileNotFoundError as exc:
            self._task_failed(exc)
            return False
        if not found:
            self._task_failed(FileNotFoundError(f"no *.pts2 file in {folder} or its subfolders"))
            return False
        log.info("%d PETS2 jobs found in %s", len(found), folder)
        return self.open_paths(found, recent=[str(folder)])

    def open_paths(self, paths: Sequence[str], recent: Optional[Sequence[str]] = None) -> bool:
        paths = [str(p) for p in paths]

        def work():
            new, failed = [], []
            for p in paths:
                try:
                    new += self.session.load(p)
                except (OSError, ValueError) as exc:
                    if len(paths) == 1:
                        raise
                    failed.append(f"{Path(p).name}: {exc}")      # one bad file must not stop a folder
            for text in failed:
                log.error("%s", text)
            return new

        def done(new_ids):
            for p in (paths if recent is None else recent):
                self.settings.add_recent(p)
            self._fill_recent()
            if self.session.datasets:
                self.tree_view.select_block(max(self.session.datasets))
            loaded = [self.session.datasets[b] for b in new_ids if b in self.session.datasets]
            jana = [ds.block_id for ds in loaded if ds.meta.source_format == "jana"]
            profiles = [ds.block_id for ds in loaded if ds.has_profiles]
            if jana and self.settings.auto_plots:
                self.show_job_plots(jana[-1])
            elif profiles and self.settings.auto_plots:
                self.open_plot("profile", profiles[-1])

        return self.runner.run(f"Loading {Path(paths[0]).name}", work, done, self._task_failed)

    def show_job_plots(self, block: int) -> None:
        """A frame plot and a reflection plot of a block (opened automatically with a JANA job)."""
        self.open_plot("frames", block)
        self.open_plot("reflections", block)

    # ------------------------------------------------------------------ tools
    def tool_values(self, spec: ToolSpec, presets: Optional[dict] = None, block: Optional[int] = None) -> dict:
        """Form values for a tool: the block (given or selected), what the tool takes from that block's job
        (spec.prefill), then explicit presets."""
        values = {}
        target = self.tree_view.selected_block() if block is None else block
        if any(f.kind == "block" for f in spec.fields) and target is not None:
            values["block"] = target
        values.update(presets or {})
        if spec.prefill:
            try:
                filled = spec.prefill(self.session, values.get("block", target)) or {}
                values = {**filled, **values}
            except Exception as exc:                       # a broken hook must not block the dialog
                log.warning("%s: could not prefill the form: %s", spec.qualname, exc)
        return values

    def open_tool(self, spec: ToolSpec, presets: Optional[dict] = None, block: Optional[int] = None):
        """Show the tool's form (or its preview dialog) for `block` (default: the selected one). Tools that can
        run without questions (spec.direct) run at once; their result goes to the log."""
        values = self.tool_values(spec, presets, block)
        if spec.direct:
            try:
                ready = spec.direct(self.session, values.get("block", block))
            except Exception:
                ready = False
            if ready:
                names = {f.name for f in spec.fields}
                try:
                    params = spec.params_cls(**{k: v for k, v in values.items() if k in names})
                except TypeError:
                    params = None
                if params is not None:
                    self.run_tool(spec, params)
                    return None
        if spec.preview:
            from .preview_dialog import PreviewDialog       # needs matplotlib
            return PreviewDialog(self, spec, values)
        return ToolDialog(self, spec, values)

    def run_tool(self, spec: ToolSpec, params, on_done: Callable[[ToolResult], None] | None = None,
                 on_error: Callable[[Exception], None] | None = None) -> bool:
        before = set(self.session.datasets)

        def done(result: ToolResult):
            if result.text:
                self.log_pane.append("RESULT", result.text)
            if result.blocks and result.blocks[-1] in self.session.datasets:
                self.tree_view.select_block(result.blocks[-1])
            new = [b for b in result.blocks if b not in before and b in self.session.datasets]
            profiles = [b for b in new if self.session.datasets[b].has_profiles]
            if profiles and self.settings.auto_plots:             # e.g. the rocking curves read from .allint files
                self.open_plot("profile", profiles[-1])
            if on_done:
                on_done(result)

        def failed(exc: Exception):
            self._task_failed(exc)
            if on_error:
                on_error(exc)

        if not self.runner.run(spec.title, lambda: spec.run(self.session, params), done, failed):
            self._set_status("Busy: wait for the running task to finish")
            return False
        return True

    def _task_failed(self, exc: Exception) -> None:
        if isinstance(exc, (ToolError, ParamError, FileNotFoundError, ValueError)):
            log.error("%s", exc)
        else:
            log.error("unexpected error: %s: %s", type(exc).__name__, exc, exc_info=exc)
        self._set_status(f"Error: {exc}")
        if self.interactive:
            messagebox.showerror("DynRockED", str(exc), parent=self)

    # ------------------------------------------------------------------ plot tabs
    def _open_tab(self, module: str, cls_name: str, *args):
        """Create a tab of class `cls_name` from dynrocked.gui.<module> (imported now: they need matplotlib), number
        its title among the tabs of the same kind, add it to the notebook and show it."""
        try:
            cls = getattr(importlib.import_module(f".{module}", __package__), cls_name)
        except ImportError as exc:
            log.error("plots need matplotlib (pip install matplotlib): %s", exc)
            if self.interactive:
                messagebox.showerror("DynRockED", "Plots need matplotlib:\n  pip install matplotlib", parent=self)
            return None
        tab = cls(self.notebook, self, *args)
        tab.title = f"{tab.title} {1 + sum(1 for t in self.plot_tabs if t.kind == tab.kind)}"
        self.notebook.add(tab, text=tab.title)
        self.plot_tabs.append(tab)
        self.notebook.select(tab)
        return tab

    def open_plot(self, kind: str, block: Optional[int] = None):
        """Add a plot tab (frames | reflections | profile) and show it."""
        if not self.session.datasets:
            self._set_status("Load data first")
            return None
        target = self.tree_view.selected_block() if block is None else block
        if kind == "profile":
            ds = self.session.datasets.get(target)
            if ds is None or not ds.has_profiles:
                found = [b for b, d in self.session.datasets.items() if d.has_profiles]
                if block is not None or not found:            # a JANA job or cif_pets has no profiles to plot
                    self._set_status("Reflection profiles need a *.rprofall / *.rprofstr file or simulated rocking curves")
                    return None
                target = found[-1]
        return self._open_tab("plot_view", "PlotTab", kind, target)

    def open_rocking(self, job=None):
        """Add a rocking-curve tab (needs no loaded data); `job` = the m42 written by the rocking-curve simulator."""
        return self._open_tab("rocking_view", "RockingTab", job)

    def open_tracker(self, folder=None):
        """Tab that keeps snapshots of the data reduction of a PETS2 job folder (git) and can watch its *.pts2."""
        if folder is None:
            bid = self.tree_view.selected_block()
            ds = self.session.datasets.get(bid) if bid is not None else None
            if ds is not None and ds.meta.source_format == "pets2":
                folder = Path(ds.meta.origin).parent
        return self._open_tab("tracker_view", "TrackerTab", folder)

    def open_completeness(self):
        """Tab with the combined completeness of the loaded PETS2 jobs (check boxes choose the data sets)."""
        return self._open_tab("completeness_view", "CompletenessTab")

    def open_orientations(self):
        """Tab with a*, b*, c* of all loaded crystals (3D overlay and pole figure)."""
        return self._open_tab("orientation_view", "OrientationTab")

    def open_distortions(self, path=None):
        """Tab for the PETS2 distortion viewer; `path` = PETS2 file with a distortions block."""
        return self._open_tab("distortion_view", "DistortionTab", path)

    def close_plot_tab(self, tab) -> None:
        if tab in self.plot_tabs:
            self.plot_tabs.remove(tab)
        self.notebook.forget(tab)
        tab.destroy()

    def show_physics(self, page: Optional[str] = None):
        """Bring the Physics tab to the front (optionally one of its pages)."""
        if self.physics_tab is not None:
            self.notebook.select(self.physics_tab)
            if page:
                self.physics_tab.show(page)
        return self.physics_tab

    def _tab_click(self, event) -> None:
        """Middle click on a plot tab closes it (the Overview tab stays)."""
        try:
            index = self.notebook.index(f"@{event.x},{event.y}")
        except tk.TclError:
            return
        widget = self.nametowidget(self.notebook.tabs()[index])
        if widget in self.plot_tabs:
            self.close_plot_tab(widget)

    # ------------------------------------------------------------------ providers for forms
    def block_choices(self) -> List[Tuple[int, str]]:
        return [(bid, ds.meta.origin.name if ds.meta.origin else "?") for bid, ds in sorted(self.session.datasets.items())]

    def source_files(self) -> List[str]:
        seen: List[str] = []
        for _, ds in sorted(self.session.datasets.items()):
            if ds.meta.origin and str(ds.meta.origin) not in seen:
                seen.append(str(ds.meta.origin))
        return seen[:1] if len(seen) == 1 else seen

    # ------------------------------------------------------------------ reactions
    def _session_event(self, event: str, bid: int) -> None:           # may run in a worker thread
        self.ui.post(self._session_changed)

    def _session_changed(self) -> None:
        self.tree_view.refresh()
        self._update_tool_states()
        self._show_overview(self.tree_view.selected_block())
        for tab in list(self.plot_tabs):
            tab.on_session_changed()

    def _block_selected(self, bid: Optional[int]) -> None:
        self._show_overview(bid)

    def _show_overview(self, bid: Optional[int]) -> None:
        ds = self.session.datasets.get(bid) if bid is not None else None
        text = describe(ds) if ds is not None else WELCOME
        self.overview.configure(state="normal")
        self.overview.delete("1.0", "end")
        self.overview.insert("1.0", text)
        for tag, mark, key in (("found", FOUND, "ok"), ("missing", MISSING, "error")):
            self.overview.tag_configure(tag, foreground=theme.color(key))
            for line, content in enumerate(text.splitlines(), 1):
                if content.lstrip().startswith(mark):
                    self.overview.tag_add(tag, f"{line}.0", f"{line}.end")
        self.overview.configure(state="disabled")

    def _tab_changed(self, _event=None) -> None:
        if self.notebook.index("current") == 0:               # files may have appeared since the last look
            self._show_overview(self.tree_view.selected_block())

    def _runner_state(self, busy: bool, label: str) -> None:
        self._set_status(f"{label} …" if busy else "Ready")
        if busy:
            self.progress.pack(side="right", padx=8)
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.pack_forget()
        for fn in list(self._busy_listeners):
            fn(busy, label)

    def _set_status(self, text: str) -> None:
        self.status.set(text)

    def add_busy_listener(self, fn: Callable[[bool, str], None]) -> None:
        self._busy_listeners.append(fn)

    def remove_busy_listener(self, fn: Callable[[bool, str], None]) -> None:
        if fn in self._busy_listeners:
            self._busy_listeners.remove(fn)

    # ------------------------------------------------------------------ scripting / tests
    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Process events until no task runs and the UI queue is empty."""
        end = time.time() + timeout
        while time.time() < end:
            self.update()
            self.ui.drain()
            if not self.runner.busy and self.ui.idle():
                self.update()
                return True
            time.sleep(0.01)
        return False

    # ------------------------------------------------------------------ shutdown
    def quit_app(self) -> None:
        self.destroy()

    def destroy(self) -> None:
        try:
            if self.state() == "normal":
                self.settings.geometry = self.geometry()
            self.settings.save()
        except tk.TclError:
            pass
        logging.getLogger("dynrocked").removeHandler(self._log_handler)
        self.session.unsubscribe(self._session_event)
        self.ui.close()
        super().destroy()
        import gc
        gc.collect()                  # free Tcl variables now, in the main thread


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dynrocked-gui", description="DynRockED graphical interface")
    parser.add_argument("files", nargs="*", help="JANA job / cif_pets files to open at start")
    args = parser.parse_args(argv)
    App(files=args.files).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
