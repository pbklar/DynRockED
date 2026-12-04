"""GUI tests: drive the real tkinter widgets without user interaction (skipped when no display)."""
import gc
import logging
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Literal

import pytest

tkinter = pytest.importorskip("tkinter")

from dynrocked.gui.app import App                      # noqa: E402
from dynrocked.gui.form import AUTO_BLOCK, ParamForm   # noqa: E402
from dynrocked.gui.settings import Settings            # noqa: E402
from dynrocked.gui.tasks import TaskRunner             # noqa: E402
from dynrocked.tools import ParamError, Registry, ToolResult, discover, param, params, tool   # noqa: E402

from conftest import TEST_DATA                     # noqa: E402

JANA = str(TEST_DATA / "6-Lens.m40")
PTS = TEST_DATA / "e21-crot-030_dead.pts2"
PROFILES = Path(__file__).parent / "data" / "example.rprofstr"
ALA = TEST_DATA / "L-alanine" / "L-alanine_3DED.pts2"


@pytest.fixture(scope="module")
def _shared_app(tmp_path_factory):
    """One window for the whole module: repeatedly creating Tk roots is unreliable on some machines."""
    try:
        a = App(settings_path=tmp_path_factory.mktemp("cfg") / "settings.json", interactive=False)
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    a.withdraw()
    yield a
    try:
        if a.winfo_exists():
            a.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def app(_shared_app):
    a = _shared_app
    a.wait_idle()
    for tab in list(a.plot_tabs):
        a.close_plot_tab(tab)
    for w in a.winfo_children():
        if isinstance(w, (tk.Toplevel, ParamForm)):
            w.destroy()
    for bid in list(a.session.datasets):
        a.session.remove(bid)
    a.wait_idle()
    gc.collect()                       # free Tcl variables of closed forms here, not in a worker thread
    a.log_pane.clear()
    a.status.set("Ready")
    a.settings.recent = []
    a.settings.auto_plots = False                # tests that count plot tabs; test_job_plots_open_with_the_job turns it on
    return a


@pytest.fixture
def job_copy(tmp_path):
    """The 6-Lens job in a temporary folder (tools may write into it)."""
    import shutil
    for ext in (".m40", ".m42", ".m50", ".m83", ".m90", ".m95", ".ref"):
        shutil.copy(TEST_DATA / f"6-Lens{ext}", tmp_path / f"6-Lens{ext}")
    return tmp_path / "6-Lens"


@params
class DemoParams:
    names: list[str] = param(label="Names", help="several values")
    mode: Literal["fast", "slow"] = param("fast", label="Mode")
    count: int = param(3, label="Count", min=1, max=10, unit="x")
    ratio: float | None = param(None, label="Ratio")
    verbose: bool = param(True, label="Verbose")
    output: Path | None = param(None, label="Out", kind="file_out")


def demo_spec():
    reg = Registry()

    @tool("demo", params=DemoParams, inputs=False, registry=reg)
    def demo(session, p):
        """Demo."""
        return ToolResult(text="ok")
    return demo.spec


# ------------------------------------------------------------------ form generation
def test_form_uses_matching_widgets(app):
    form = ParamForm(app, demo_spec())
    assert isinstance(form.widgets["names"], ttk.Entry)
    assert isinstance(form.widgets["mode"], ttk.Combobox) and list(form.widgets["mode"]["values"]) == ["fast", "slow"]
    assert isinstance(form.widgets["count"], ttk.Spinbox)
    assert isinstance(form.widgets["verbose"], ttk.Checkbutton)
    assert form.vars["count"].get() == "3" and form.vars["verbose"].get() is True


def test_form_reads_values_and_builds_dataclass(app):
    form = ParamForm(app, demo_spec())
    form.vars["names"].set('a "b c" d')
    form.vars["mode"].set("slow")
    form.vars["count"].set("7")
    form.vars["ratio"].set("0.25")
    form.vars["verbose"].set(False)
    p = form.get_params()
    assert (p.names, p.mode, p.count, p.ratio, p.verbose, p.output) == (["a", "b c", "d"], "slow", 7, 0.25, False, None)
    assert "--mode slow" in form.preview.get() and "--no-verbose" in form.preview.get()


def test_form_reports_all_problems_at_once(app):
    form = ParamForm(app, demo_spec())
    form.vars["count"].set("11")
    form.vars["ratio"].set("abc")
    with pytest.raises(ParamError, match="3 parameters"):             # names missing, count > max, ratio not a number
        form.get_params()
    assert form._errors["count"].winfo_manager() and "maximum" in form._errors["count"]["text"]
    assert "not a number" in form._errors["ratio"]["text"]
    assert form.preview.get().startswith("(complete the form")
    form.vars["names"].set("x"); form.vars["count"].set("2"); form.vars["ratio"].set("")
    form.get_params()
    assert not form._errors["count"].winfo_manager()                   # error text hidden again


def test_every_registered_tool_gets_a_form(app):
    reg = discover()
    assert len(reg) >= 4
    for spec in reg.all():
        form = ParamForm(app, spec)
        assert set(form.widgets) == {f.name for f in spec.fields if f.kind not in ("apply", "action")}   # buttons


def test_block_dropdown_follows_session(app):
    spec = discover().get("jana/shell-stats")
    form = ParamForm(app, spec, blocks=app.block_choices)
    assert list(form.widgets["block"]["values"]) == [AUTO_BLOCK]
    app.open_paths([JANA]); assert app.wait_idle()
    form.refresh_blocks()
    assert list(form.widgets["block"]["values"])[1].startswith("1  6-Lens")
    form.set_value("block", 1)
    assert form.get_params().block == 1


# ------------------------------------------------------------------ application
def test_open_file_fills_tree_overview_and_log(app):
    app.open_paths([JANA])
    assert app.wait_idle()
    tree = app.tree_view.tree
    assert tree.item("b1", "text").startswith("Block 1: 6-Lens")
    children = [tree.item(c, "text") for c in tree.get_children("b1")]
    assert "62 frames" in children and "4912/5932 reflections" in children
    assert any("Robs 6.90 %" in c for c in children)
    assert "62 frames" in app.overview.get("1.0", "end")               # first block got selected automatically
    assert "Added Block 1" in app.log_pane.contents()
    assert app.settings.recent[0] == JANA


def test_tools_menu_is_enabled_only_with_data(app):
    entries = [(m, i) for m, i, s in app._tool_entries if s.inputs]
    assert entries and all(m.entrycget(i, "state") == "disabled" for m, i in entries)
    app.open_paths([JANA]); assert app.wait_idle()
    assert all(m.entrycget(i, "state") == "normal" for m, i in entries)


def test_run_tool_from_dialog_on_the_loaded_job(app):
    app.open_paths([JANA]); assert app.wait_idle()
    dlg = app.open_tool(discover().get("jana/merged-r"))
    assert dlg.form.vars["block"].get().startswith("1  6-Lens")            # the selected block is preset
    dlg.form.vars["friedel"].set(True)
    assert "jana merged-r" in dlg.form.preview.get() and "--friedel" in dlg.form.preview.get()
    dlg.run(); assert app.wait_idle()
    assert "Number of duplicates" in dlg.message["text"] and "MRobs" in app.log_pane.contents()
    dlg.destroy()


def test_errors_are_shown_not_raised(app):
    app.open_paths([JANA]); assert app.wait_idle()
    dlg = app.open_tool(discover().get("jana/abs-structure"))                 # no 6-Lens_INV.m83: the form opens
    dlg.run(); assert app.wait_idle()
    assert "6-Lens_INV.m83 not found" in dlg.message["text"] and "not found" in app.log_pane.contents()
    dlg.destroy()
    dlg = app.open_tool(discover().get("jana/shell-stats"))
    dlg.form.vars["shells"].set("0")
    dlg.run()                                                          # client-side validation, no task started
    assert "needs attention" in dlg.message["text"] and not app.runner.busy
    dlg.destroy()


def test_prefilled_form_and_direct_run(app, job_copy):
    app.open_paths([str(job_copy) + ".m40"]); assert app.wait_idle()
    dlg = app.open_tool(discover().get("jana/update-cif"))
    assert dlg.form.vars["output"].get() == str(job_copy.with_name("6-Lens_updated.cif"))   # default typed in
    dlg.destroy()
    dlg = app.open_tool(discover().get("jana/ref-summary"))
    assert dlg.form.vars["paths"].get() == str(job_copy.parent) and dlg.form.vars["output"].get().endswith("R-factors.csv")
    dlg.destroy()
    import shutil
    shutil.copy(job_copy.with_suffix(".m83"), job_copy.with_name("6-Lens_INV.m83"))
    assert app.open_tool(discover().get("jana/abs-structure")) is None        # runs at once, no form
    assert app.wait_idle() and "JANA2020 can now calculate" in app.log_pane.contents()


def test_preview_dialog_checks_frames_and_writes_after_apply(app, job_copy):
    from dynrocked.gui.preview_dialog import PreviewDialog
    from dynrocked.io.jana import read_m42
    app.open_paths([str(job_copy) + ".m40"]); assert app.wait_idle()
    dlg = app.open_tool(discover().get("jana/frame-check"))
    assert isinstance(dlg, PreviewDialog) and "apply" not in dlg.form.widgets
    dlg.form.vars["k"].set("2.5")
    dlg.refresh()
    assert "Suggested for deactivation (3)" in dlg.text.get("1.0", "end") and len(dlg.figure.axes) == 1
    assert dlg.figure.axes[0].get_xlabel() == "Virtual Frame ID" and str(dlg.apply_button["state"]) == "normal"
    dlg.form.vars["k"].set("abc")
    dlg.refresh()
    assert "not a number" in dlg.message["text"] or "attention" in dlg.message["text"]
    assert str(dlg.apply_button["state"]) == "disabled"
    dlg.form.vars["k"].set("2.5")
    dlg.refresh()
    dlg.apply(); assert app.wait_idle()                               # app.interactive is False: no question
    flags = read_m42(job_copy.with_suffix(".m42"))["frames"]["in_refinement"]
    assert [i + 1 for i, v in enumerate(flags) if not v] == [5, 6, 7]
    assert job_copy.with_name("6-Lens.m42.bak").exists()
    assert app.session.datasets[1].frames["in_refinement"].sum() == 59      # session updated as well
    dlg.refresh()
    assert "No frames to deactivate" in dlg.text.get("1.0", "end") and str(dlg.apply_button["state"]) == "disabled"
    dlg.destroy()


def test_thickness_preview_updates_live(app, job_copy):
    app.open_paths([str(job_copy) + ".m40"]); assert app.wait_idle()
    dlg = app.open_tool(discover().get("jana/thickness-batches"))
    assert "plot" not in dlg.form.widgets
    dlg.form.vars["batches"].set("4")
    dlg.refresh()
    assert "4 thickness batches" in dlg.text.get("1.0", "end") and "4 thickness batches" in dlg.figure.axes[0].get_title("left")
    dlg.form.vars["batches"].set("7")
    for _ in range(40):                                                 # the debounced refresh fires by itself
        app.update(); __import__("time").sleep(0.01)
    assert "7 thickness batches" in dlg.text.get("1.0", "end")
    original = job_copy.with_suffix(".m42").read_text()
    dlg.apply(); assert app.wait_idle()
    assert job_copy.with_suffix(".m42").read_text() != original and job_copy.with_name("6-Lens.m42.bak").read_text() == original
    dlg.destroy()


def test_job_plots_open_with_the_job(app):
    app.settings.auto_plots = True
    app.open_paths([JANA]); assert app.wait_idle()
    kinds = [t.kind for t in app.plot_tabs]
    assert kinds == ["frames", "reflections"]
    frames = app.plot_tabs[0]
    assert frames.x_var.get() == "Virtual Frame ID" and "Virtual Frame ID" in frames.x_box["values"]
    assert frames.figure.axes[0].get_xlabel() == "Virtual Frame ID" and "62 frames" in frames.message["text"]
    app.open_paths([str(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")]); assert app.wait_idle()
    assert len(app.plot_tabs) == 2                                      # only JANA jobs open plots


def test_loading_a_bad_file_is_reported(app, tmp_path):
    bad = tmp_path / "x.txt"; bad.write_text("nope")
    app.open_paths([str(bad)]); assert app.wait_idle()
    assert "unknown file type" in app.log_pane.contents()
    assert "Error" in app.status.get()


def test_context_menu_offers_block_tools(app):
    app.open_paths([JANA]); assert app.wait_idle()
    menu = tk.Menu(app)
    app._block_context_menu(menu, 1)
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]
    assert "Merged R factors…" in labels and "Check frames…" in labels and "Remove block" in labels
    assert "Duplicate block" in labels
    app.session.copy(1); assert app.wait_idle()
    assert sorted(app.session.datasets) == [1, 2]


def test_plot_tabs_draw_follow_session_and_close(app):
    app.open_paths([JANA]); assert app.wait_idle()
    tab = app.open_plot("reflections", 1)
    assert tab in app.plot_tabs and app.notebook.select() == str(tab)
    assert (tab.x_var.get(), tab.y_var.get()) == ("Fo", "Fc") and len(tab.figure.axes[0].lines) == 2   # data + diagonal
    assert "5932 reflections" in tab.message["text"]

    tab.y_var.set("R-factor"); tab.x_var.set("g"); tab.bin_var.set("100")
    tab.plot(add=False)
    tab.where_var.set("g 0 1.3"); tab.plot(add=True)
    assert len(tab.specs) == 2 and tab.figure.axes[0].get_legend() is not None
    tab.bin_var.set("x"); tab.plot(add=True)                                  # bad input: message, nothing changes
    assert "whole number" in tab.message["text"] and len(tab.specs) == 2
    tab.where_var.set("Nope > 1"); tab.bin_var.set("1"); tab.plot(add=True)
    assert "invalid filter" in tab.message["text"] and len(tab.specs) == 2

    app.theme_var.set("dark"); app._theme_chosen()
    from matplotlib.colors import to_rgb
    from dynrocked.gui import theme
    from dynrocked.plotting.style import look
    assert tab.figure.get_facecolor()[:3] == to_rgb(look(theme.current()).surface)    # redrawn for the new theme
    app.theme_var.set("light"); app._theme_chosen()
    assert tab.figure.get_facecolor()[:3] == to_rgb(look("light").surface)

    app.session.copy(1); assert app.wait_idle()                               # second block appears in the dropdown
    assert any(v.startswith("Block 2") for v in tab.block_box["values"]) and "all blocks" in tab.block_box["values"]
    app.session.remove(1); assert app.wait_idle()
    assert tab.specs == [] and "Block 1" not in " ".join(tab.block_box["values"])

    app.close_plot_tab(tab)
    assert tab not in app.plot_tabs and str(tab) not in app.notebook.tabs()


def test_profile_and_frame_tabs(app):
    app.open_paths([str(PROFILES)]); assert app.wait_idle()
    app.open_paths([JANA]); assert app.wait_idle()
    assert app.open_plot("profile", 2) is None                          # JANA jobs have no profiles
    prof = app.open_plot("profile", 1)
    first = prof.hkl_var.get()
    assert len(first.split()) == 3 and prof.figure.axes[0].lines
    prof.step_hkl()
    assert prof.hkl_var.get() != first
    prof.hkl_var.set("9 9 9"); prof.plot(add=False)
    assert "has no values" in prof.message["text"]
    frames = app.open_plot("frames", 2)
    assert (frames.x_var.get(), frames.y_var.get()) == ("Virtual Frame ID", "scale") and "62 frames" in frames.message["text"]
    assert [t.title for t in app.plot_tabs] == ["Profile 1", "Frames 1"]
    assert app.plot_menu.entrycget(0, "state") == "normal"
    for t in list(app.plot_tabs):
        app.close_plot_tab(t)


def test_plot_menu_needs_data(app):
    assert app.open_plot("reflections") is None
    assert all(app.plot_menu.entrycget(i, "state") == "disabled" for i in range(3))
    labels = {app.plot_menu.entrycget(i, "label"): app.plot_menu.entrycget(i, "state")
              for i in range(app.plot_menu.index("end") + 1) if app.plot_menu.type(i) == "command"}
    assert labels["Orientations of crystals (a*, b*, c*)"] == "disabled"
    assert labels["Rocking curves of a JANA job…"] == "normal" and labels["PETS2 distortions…"] == "normal"
    app.open_paths([JANA]); assert app.wait_idle()
    assert app.plot_menu.entrycget(3, "state") == "normal"


def test_orientation_tab_follows_the_session(app):
    from dynrocked.gui import theme
    tab = app.open_orientations()
    assert tab in app.plot_tabs and "Load cif_pets" in str([c.cget("text") for c in tab.winfo_children()[0].winfo_children()])
    assert len(tab.figure.axes) == 0 and tab.message["text"] == ""                       # nothing loaded: hint only
    app.open_paths([JANA, str(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")]); assert app.wait_idle()
    assert len(tab.figure.axes) == 2 and "2 crystals" in tab.message["text"]
    tab.view_var.set("3d"); tab.redraw()
    assert len(tab.figure.axes) == 1 and tab.figure.axes[0].name == "3d"
    tab.view_var.set("stereo"); tab.reference_var.set("mid"); tab.lines_var.set(False); tab.redraw()
    assert len(tab.figure.axes) == 1 and tab.figure.axes[0].name == "rectilinear"
    app.theme_var.set("dark"); app._theme_chosen(); app.theme_var.set("light"); app._theme_chosen()
    app.session.remove(1); assert app.wait_idle()
    assert "1 crystal;" in tab.message["text"]
    app.close_plot_tab(tab)
    assert tab not in app.plot_tabs


def test_distortion_tab_demo_file_and_errors(app, tmp_path):
    tab = app.open_distortions()
    assert tab.explorer is None and len(tab.fig_p.axes) == 0
    tab.show_controls(); assert "first" in tab.message["text"]
    assert not tab.load() and "Enter or browse" in tab.message["text"]
    assert not tab.load(tmp_path / "missing.pts2") and tab.explorer is None
    tab.load_demo()
    assert tab.explorer is not None and len(tab.fig_p.axes) == 2 and tab.window.winfo_exists()
    assert len(tab.explorer.S) == 30
    tab.explorer.S["exag"].set_val(8.0)
    assert tab.load(str(TEST_DATA / "e21-crot-030_dead.pts2"))
    assert tab.explorer.S["rad_0_3"].val == pytest.approx(0.216, abs=1e-3) and "e21-crot-030_dead.pts2" in tab.fig_p._suptitle.get_text()
    tab.explorer.S["exag"].set_val(9.0)
    app.theme_var.set("dark"); app._theme_chosen()
    assert tab.explorer.S["exag"].val == 9.0 and tab.explorer.lk.surface == "#1a1a19"      # rebuilt in the new theme, values kept
    app.theme_var.set("light"); app._theme_chosen()
    window = tab.window
    app.close_plot_tab(tab)
    assert tab not in app.plot_tabs and not window.winfo_exists()


def test_distortion_tab_opens_a_given_file(app):
    tab = app.open_distortions(str(TEST_DATA / "e21-crot-030_dead.pts2"))
    assert tab.explorer is not None and "percent" in tab.message["text"]
    app.close_plot_tab(tab)


@pytest.fixture
def rocking_job(tmp_path, jana_ds):
    import shutil
    from dynrocked.io.rocking import prepare_rocking_job
    from test_rocking import simulate_allint
    for ext in (".m40", ".m42", ".m50", ".m90", ".m95"):
        shutil.copy(TEST_DATA / f"6-Lens{ext}", tmp_path / f"6-Lens{ext}")
    job = prepare_rocking_job(tmp_path / "6-Lens.m42", frame=10, steps=9)
    simulate_allint(job, jana_ds)
    return job


def test_rocking_tab_loads_lists_and_shows_profiles(app, rocking_job, tmp_path):
    tab = app.open_rocking(rocking_job.job)
    assert tab in app.plot_tabs and app.wait_idle()
    assert tab.rc is not None and "rocking curves of block 1, frame 10 (9 points)" in tab.message["text"]
    assert app.notebook.tab(tab, "text") == "Rocking b1f10"
    rows = [tab.tree.item(i, "values") for i in tab.tree.get_children()]
    assert len(rows) == len(tab.rc.table)
    sgs = [abs(float(r[1])) for r in rows]
    assert sgs == sorted(sgs)                                            # listed by |Sg|
    assert len(tab.figure.axes) == 16                                    # overview grid 4x4

    first = tab.tree.get_children()[0]
    tab.tree.selection_set(first)
    app.update()
    assert tab.selected == tab._rows[first] and len(tab.figure.axes) == 1
    assert tab.hkl_var.get() == " ".join(map(str, tab.selected)) and "Rocking curve" in tab.figure.axes[0].get_title("left")

    tab.hkl_var.set("99 99 99"); tab.go_to_hkl()
    assert "not in the rocking curves" in tab.message["text"] and tab.selected == tab._rows[first]
    tab.hkl_var.set("x"); tab.go_to_hkl()
    assert "three integers" in tab.message["text"]
    other = tab._rows[tab.tree.get_children()[3]]
    tab.hkl_var.set(" ".join(map(str, other))); tab.go_to_hkl()
    assert tab.selected == other

    tab.usable_var.set(True); tab._fill_list()                           # filter keeps only usable reflections
    assert len(tab.tree.get_children()) == int(tab.rc.table["use"].sum())
    tab.show_overview()
    tab.size_var.set("2"); tab._size_changed()
    assert tab.selected is None and len(tab.figure.axes) == 4

    app.theme_var.set("dark"); app._theme_chosen(); app.theme_var.set("light"); app._theme_chosen()
    out = tab.save_csv(tmp_path / "p.csv")
    assert out.read_text().startswith("HKL,g,d2x")
    app.close_plot_tab(tab)
    assert tab not in app.plot_tabs


def test_rocking_tab_reports_missing_files_and_input(app, tmp_path):
    tab = app.open_rocking()
    assert tab.rc is None and not tab.load()                              # nothing entered
    assert "Enter or browse" in tab.message["text"]
    tab.load(tmp_path / "nothing.m42"); assert app.wait_idle()
    assert "rocking simulate" in tab.message["text"] and tab.rc is None and len(tab.tree.get_children()) == 0
    tab.go_to_hkl(); assert "Load a job first" in tab.message["text"]
    with pytest.raises(ValueError):
        tab.save_csv(tmp_path / "x.csv")


def test_settings_roundtrip(tmp_path):
    s = Settings(path=tmp_path / "s.json")
    s.add_recent("a"); s.add_recent("b"); s.add_recent("a")
    s.theme = "dark"
    s.save()
    back = Settings.load(tmp_path / "s.json")
    assert back.recent == ["a", "b"] and back.theme == "dark"
    assert Settings.load(tmp_path / "missing.json").recent == []
    (tmp_path / "bad.json").write_text("{not json")
    assert Settings.load(tmp_path / "bad.json").theme == "light"        # corrupt file -> defaults


# ------------------------------------------------------------------ PETS2 jobs, profiles, simulator, physics tab
def _menu_labels(app, bid):
    menu = tk.Menu(app, tearoff=False)
    app._block_context_menu(menu, bid)
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]
    menu.destroy()
    return labels


def test_pets2_folder_is_grouped_with_its_tools(app, tmp_path):
    import shutil
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    shutil.copy(PTS, tmp_path / "a" / "one.pts2")
    shutil.copy(PTS, sub / "two.pts2")
    shutil.copy(PROFILES, sub / "two.rprofstr")
    assert app.open_pets_folder(tmp_path); assert app.wait_idle()
    assert len(app.session.datasets) == 2 and app.settings.recent == [str(tmp_path)]
    groups = app.tree_view.tree.get_children("")
    assert len(groups) == 1 and app.tree_view.tree.item(groups[0], "text") == "PETS2 jobs (2)"
    app.tree_view.tree.selection_set(groups[0])
    assert app.tree_view.selected_block() is None                       # a group row is no block
    two = next(b for b, ds in app.session.datasets.items() if ds.meta.origin.name == "two.pts2")
    labels = _menu_labels(app, two)
    assert labels[:4] == ["Aperpixel (detector calibration)…", "PETS2 distortion viewer…", "Smooth image list columns…",
                          "Virtual and real frame numbers…"]
    assert {"Show distortions", "Open two.rprofstr", "Plot images"} <= set(labels)
    assert "Plot reflection profile" not in labels and "Rocking-curve simulator…" not in labels
    assert "Open two.rprofstr" not in _menu_labels(app, 3 - two)
    app.open_paths([JANA]); assert app.wait_idle()
    jana = _menu_labels(app, 3)
    assert "Rocking-curve simulator…" in jana and "Plot reflection profile" not in jana and "Plot reflections" in jana
    assert app.plot_menu.entrycget(app._profile_entry, "state") == "disabled"       # no profiles loaded
    app.open_paths([str(sub / "two.rprofstr")]); assert app.wait_idle()
    assert "Plot reflection profile" in _menu_labels(app, 4)
    assert app.plot_menu.entrycget(app._profile_entry, "state") == "normal"
    assert not app.open_pets_folder(tmp_path / "missing")


def test_rocking_simulator_writes_and_reads_the_job(app, job_copy):
    from test_rocking import simulate_allint
    from dynrocked.io.rocking import RockingJob, refinement_cycles
    app.open_paths([str(job_copy.with_suffix(".m40"))]); assert app.wait_idle()
    spec = discover().get("rocking/simulate")
    dlg = app.open_tool(spec, block=1)
    assert dlg.run_button["text"] == "Write JANA job" and set(dlg.action_buttons) == {"load"}
    assert dlg.action_buttons["load"]["text"] == "Read .allint files as block"
    dlg.form.vars["frame"].set("10"); dlg.form.vars["steps"].set("5")
    dlg.run(action="load"); assert app.wait_idle()                         # nothing simulated yet
    assert "rocking-curve simulator" in dlg.message["text"] and len(app.session.datasets) == 1
    dlg.run(); assert app.wait_idle()
    job_path = job_copy.parent / "6-Lens_RCb1f10.m42"
    assert job_path.exists() and refinement_cycles(job_path.with_suffix(".m50").read_text()) == 0
    simulate_allint(RockingJob.load(job_path), app.session.datasets[1])
    app.settings.auto_plots = True
    dlg.run(action="load"); assert app.wait_idle()
    app.settings.auto_plots = False
    ds = app.session.datasets[2]
    assert ds.kind == "Rocking curves" and ds.has_profiles and "Ic" in ds.reflections
    assert "Io" not in ds.reflections or ds.reflections["Io"].isna().all()                # Icalc only
    assert [t.title for t in app.plot_tabs] == ["Profile 1"]                            # opened for the new block
    dlg.destroy()


def test_physics_tab_is_always_there(app):
    tab = app.show_physics("particle")
    assert tab is not None and app.notebook.select() == str(tab)
    particle = tab.pages["particle"]
    particle.set_input("electron", "energy", 200, "keV")
    assert ("Wavelength λ (relativistic)", "2.507934", "pm") in particle.table.rows()
    bragg, detector = tab.pages["bragg"], tab.pages["detector"]
    lam = lambda page: float(page.lam_var.get())
    assert lam(bragg) == lam(detector) == pytest.approx(0.02507934, rel=1e-5)       # both follow the particle page
    bragg.lam_var.set("0.0197")                                                      # edited: no longer follows
    particle.set_input("electron", "energy", 300, "keV")
    assert lam(bragg) == 0.0197 and lam(detector) == pytest.approx(0.01968749, rel=1e-5)
    bragg.use_particle_wavelength()
    assert lam(bragg) == pytest.approx(0.01968749, rel=1e-5)
    particle.set_input("electron", "beta", 1.5)
    assert particle.msg["text"] and particle.table.rows() == []
    comp = tab.show("composition")
    comp.formula_var.set("CuSO4·5H2O"); comp.refresh()
    assert comp.molar_mass == pytest.approx(249.677, abs=1e-3) and comp.table.rows()[-1][:2] == ("Total", "21")
    ff = tab.show("formfactors")
    ff.elements_var.set("1-3, O"); ff.refresh()
    assert len(ff.plot.figure.axes[0].lines) >= 4 and not ff.msg["text"]
    ff.elements_var.set("Xx"); ff.refresh()
    assert ff.msg["text"]
    app.theme_var.set("dark"); app._theme_chosen(); app.theme_var.set("light"); app._theme_chosen()
    for key in ("bragg", "detector", "range"):
        page = tab.show(key); page.refresh()
        assert not page.msg["text"], key


def test_pets2_menu_and_job_context_menu(app):
    labels = [app.pets_menu.entrycget(i, "label") for i in range(app.pets_menu.index("end") + 1)
              if app.pets_menu.type(i) == "command"]
    assert labels[:5] == ["Open PETS2 job(s)…", "Open PETS2 jobs in folder (with subfolders)…",
                          "Completeness of the loaded PETS2 jobs…", "Track data reduction…",
                          "Orientations of crystals (a*, b*, c*)"]
    assert "Aperpixel (detector calibration)…" in labels
    app.open_paths([str(ALA)]); assert app.wait_idle()
    menu = _menu_labels(app, 1)
    assert {"Completeness of PETS2 jobs…", "Track data reduction…", "Aperpixel (detector calibration)…"} <= set(menu)
    dlg = app.open_tool(discover().get("pets/aperpixel"), block=1)
    assert float(dlg.form.vars["wavelength"].get()) == pytest.approx(0.0251)
    dlg.form.vars["camera_length"].set("600")
    dlg.run(); assert app.wait_idle()
    assert "Aperpixel" in app.log_pane.contents()
    dlg.destroy()


def test_completeness_tab_with_check_boxes(app, tmp_path):
    import shutil
    from dynrocked.io.pets import read_cif_pets, write_cif_pets
    ds = read_cif_pets(ALA.with_suffix(".cif_pets"))
    paths = []
    for name, rest in (("a", 0), ("b", 1)):
        (tmp_path / name).mkdir()
        part = ds.copy()
        part.reflections = ds.reflections[ds.reflections["zone_id"] % 2 == rest].reset_index(drop=True)
        write_cif_pets(part, tmp_path / name / f"{name}.cif_pets")
        shutil.copy(ALA, tmp_path / name / f"{name}.pts2")
        paths.append(str(tmp_path / name / f"{name}.pts2"))
    shutil.copy(PTS, tmp_path / "none.pts2")                               # no cif_pets yet
    paths.append(str(tmp_path / "none.pts2"))
    app.open_paths(paths); assert app.wait_idle()
    tab = app.open_completeness(); assert app.wait_idle()
    assert tab.chosen() == [1, 2] and tab.set_tree.set("3", "use") == "☐"
    both = tab.result.completeness
    assert "Combined completeness" in tab.message["text"] and len(tab.shell_tree.get_children()) == 11
    assert tab.set_tree.set("1", "only") != "" and float(tab.set_tree.set("1", "compl")) < both
    tab.toggle(3)
    assert "no cif_pets yet" in tab.message["text"] and tab.chosen() == [1, 2]
    tab.toggle(2); assert tab.set_tree.set("2", "use") == "☐"
    tab.recalculate(); assert app.wait_idle()
    assert tab.result.completeness < both and tab.set_tree.set("2", "compl") == ""
    tab.laue_var.set(next(k for k in tab._labels if k.startswith("-1 "))); tab.shells_var.set("4")
    tab.dmax_var.set("1.2"); tab.spacing_var.set("width")
    tab.recalculate(); assert app.wait_idle()
    assert tab.result.laue == "-1" and tab.result.dstar_max == 1.2 and len(tab.shell_tree.get_children()) == 5
    tab.dmax_var.set("-1")
    assert not tab.recalculate() and "positive" in tab.message["text"]
    tab._set_all(False)
    assert not tab.recalculate() and "at least one" in tab.message["text"]
    assert tab.save_csv(tmp_path / "c.csv").read_text().startswith("shell,")
    app.session.remove(1); assert app.wait_idle()
    assert set(tab.checks) == {2, 3}
    app.theme_var.set("dark"); app._theme_chosen(); app.theme_var.set("light"); app._theme_chosen()


@pytest.mark.skipif(not __import__("shutil").which("git"), reason="git not installed")
def test_tracker_tab_snapshots_and_monitoring(app, tmp_path):
    import os
    import shutil
    import time
    job = tmp_path / "job"
    (job / "job_petsdata" / "logs").mkdir(parents=True)
    shutil.copy(ALA, job / "job.pts2")
    (job / "job_petsdata" / "logs" / "job.logfi").write_text(
        "Info: Estimated Laue class: mmm\n\nStatistics for Laue class mmm\n"
        " d*-range    d-range  Nobs  Nall  Nthr  compl.  rdnd.     I/s Rint(obs) Rint(all)\n"
        "0.00-0.93   Inf-1.08   192   201   244    0.82   3.20   87.38      8.05      8.06\n"
        " ---------------------------------------------------------------------------\n"
        "0.00-2.00  Inf.-0.50  1036  1145  2055    0.56   3.01   37.80     11.08     11.09\n")
    app.open_paths([str(job / "job.pts2")]); assert app.wait_idle()
    app.tree_view.select_block(1)
    tab = app.open_tracker(); assert app.wait_idle()
    assert tab.repo.root == job.resolve() and "No snapshots yet" in tab.message["text"]
    assert tab.title == "Tracker 1"
    tab.note_var.set("first try")
    assert tab.take_snapshot(); assert app.wait_idle()
    assert tab.tree.get_children() == ("1",) and tab.tree.set("1", "note") == "first try"
    assert tab.tree.set("1", "compl") == "0.56" and tab.tree.set("1", "nobs") == "1036" and tab.note_var.get() == ""
    tab.show_status(); assert app.wait_idle()
    assert "No pending changes" in tab.message["text"]
    assert tab.tree.set("1", "rint") == "11.08" and tab.tree.set("1", "rall") == "11.09" and tab.tree.set("1", "cc") == ""
    tab.tree.selection_set("1"); app.update(); assert app.wait_idle()
    tab._row_selected(); assert app.wait_idle()
    shown = tab.text.get("1.0", "end")
    assert "first try" in shown and "0.00-0.93" in shown and "Statistics for Laue class mmm" in shown   # all shells
    tab._selected_logfi(); assert app.wait_idle()
    assert "Statistics for Laue class mmm" in tab.text.get("1.0", "end")
    # monitoring: a saved *.pts2 gives a snapshot at the next check
    tab.settle = 0.0
    tab.interval_var.set("3600")
    assert tab.start_monitor(); assert app.wait_idle()
    assert tab.monitor_var.get() and "monitoring job.pts2" in tab.monitor_label["text"]
    pts = job / "job.pts2"
    pts.write_text(pts.read_text() + "\n# saved by PETS2\n")
    past = time.time() - 60
    os.utime(pts, (past, past))
    assert tab.tick() == ["job.pts2"]; assert app.wait_idle()
    assert tab.tree.get_children()[0] == "2" and tab.tree.set("2", "note") == "auto: job.pts2 saved"
    assert "last automatic snapshot #2" in tab.monitor_label["text"]
    assert tab.tick() == []                                               # nothing new
    tab.show_compare(); assert app.wait_idle()
    assert "Overview" in tab.text.get("1.0", "end")
    assert not tab.set_folder(tmp_path / "missing") and "Not a folder" in tab.message["text"]
    tab.set_folder(tmp_path); assert app.wait_idle()
    assert not tab.monitor_var.get() and tab.watcher is None                # another folder stops monitoring
    assert "No *.pts2" in tab.message["text"] or tab.snapshots == []
    tab.start_monitor(); app.close_plot_tab(tab)                            # closing stops the timer
    assert app.wait_idle()


def test_overview_shows_path_and_job_files(app, job_copy):
    app.open_paths([str(job_copy.with_suffix(".m40"))]); assert app.wait_idle()
    app._show_overview(1)
    text = app.overview.get("1.0", "end")
    assert f"path: {job_copy.parent.resolve()}" in text and "job files: 7 of 8 found" in text
    assert "✗ m80  MISSING" in text and "✓ m83  found" in text
    assert len(app.overview.tag_ranges("missing")) == 2 and len(app.overview.tag_ranges("found")) == 14
    job_copy.with_suffix(".ref").unlink()
    app.notebook.select(0)
    app._tab_changed()                                        # re-read when the tab is shown again
    assert "✗ ref  MISSING" in app.overview.get("1.0", "end")


# ------------------------------------------------------------------ infrastructure
def test_task_runner_runs_one_task_at_a_time(app):
    gate = threading.Event()
    seen = []
    runner = TaskRunner(app.ui, on_state=lambda busy, label: seen.append(busy))
    results = []
    assert runner.run("slow", lambda: (gate.wait(5), 42)[1], on_done=results.append)
    assert runner.busy and runner.run("second", lambda: 1) is False
    gate.set()
    for _ in range(300):
        app.update(); app.ui.drain()
        if not runner.busy:
            break
    assert results == [42] and seen == [True, False]


def test_task_exceptions_reach_on_error(app):
    errors = []
    runner = TaskRunner(app.ui)

    def boom():
        raise RuntimeError("kaputt")

    runner.run("boom", boom, on_error=errors.append)
    for _ in range(300):
        app.update(); app.ui.drain()
        if not runner.busy:
            break
    assert [str(e) for e in errors] == ["kaputt"]


def test_ui_queue_runs_callbacks_posted_from_threads(app):
    out = []
    app.ui.drain()                                                     # startup log messages
    t = threading.Thread(target=lambda: app.ui.post(out.append, "from thread"))
    t.start(); t.join()
    assert app.ui.drain() == 1 and out == ["from thread"]


def test_zz_closing_saves_settings_and_removes_log_handler(app):
    """Keep this test last: it closes the shared window."""
    dynrocked_logger = logging.getLogger("dynrocked")
    assert app._log_handler in dynrocked_logger.handlers
    path = app.settings.path
    app.settings.add_recent("C:/x/y.m40")
    app.quit_app()
    assert app._log_handler not in dynrocked_logger.handlers
    assert Settings.load(path).recent == ["C:/x/y.m40"]
