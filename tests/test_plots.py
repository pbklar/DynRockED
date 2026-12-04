"""Plot data preparation, figure builders and the plot CLI tools (no display needed)."""
import json
import subprocess
import sys

import numpy as np
import pytest

from dynrocked import Session
from dynrocked.cli.main import main
from dynrocked.ops.plotdata import (R_FACTOR, PlotError, frame_series, hkl_list, most_measured_hkl, next_hkl,
                                parse_hkl, profile_series, reflection_series, resolve_column)

from conftest import TEST_DATA

JANA = str(TEST_DATA / "6-Lens.m40")
CIF = str(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")


# ------------------------------------------------------------------ data preparation
def test_reflection_series_is_sorted_and_counts_rall(jana_ds):
    s = reflection_series(jana_ds, "Fo", "Fc")
    assert s.n == 5932 and np.all(np.diff(s.x) >= 0)
    assert s.rall == pytest.approx(jana_ds.meta.stats["Rall"])             # same R as the block statistics


def test_filter_and_old_dynrock_spelling(jana_ds):
    s = reflection_series(jana_ds, "ZoneID", "Fo", where="g 0 1.0")         # triplet filter + old column name
    assert s.xname == "zone_id" and s.n == int(((jana_ds.reflections.g >= 0) & (jana_ds.reflections.g <= 1)).sum())
    assert reflection_series(jana_ds, "g", "Fo", where="DSg > 0.0025").n == int((jana_ds.reflections.DSg > 0.0025).sum())


def test_binned_r_factor_matches_manual_calculation(jana_ds):
    s = reflection_series(jana_ds, "g", R_FACTOR, bin=100)
    r = jana_ds.reflections.sort_values("g", kind="stable").iloc[:100]
    expected = (r.Fo - r.Fc).abs().sum() / r.Fo.abs().sum()
    assert len(s.x) == 5932 // 100 and s.y[0] == pytest.approx(expected)
    assert s.x[0] == pytest.approx(r.g.mean())


def test_binned_average_and_single_reflection_r(jana_ds):
    s = reflection_series(jana_ds, "g", "Fo", bin=50)
    assert len(s.x) == 5932 // 50
    single = reflection_series(jana_ds, "g", R_FACTOR)
    assert len(single.x) <= 5932 and np.all(np.isfinite(single.y))


def test_errors_are_plot_errors(jana_ds, cif_ds):
    with pytest.raises(PlotError, match="no column 'nope'"):
        reflection_series(jana_ds, "Fo", "nope")
    with pytest.raises(PlotError, match="invalid filter"):
        reflection_series(jana_ds, "Fo", "Fc", where="Nope > 1")
    with pytest.raises(PlotError, match="larger than"):
        reflection_series(jana_ds, "Fo", "Fc", where="g < 0.3", bin=100000)
    with pytest.raises(PlotError, match="needs both"):
        reflection_series(cif_ds, "g", R_FACTOR)                           # cif_pets has no Fc
    with pytest.raises(PlotError):
        reflection_series(jana_ds, "Fo", "Fc", bin=0)
    assert resolve_column(jana_ds.frames, "ALPHA") == "alpha"


def test_frame_series(jana_ds):
    s = frame_series(jana_ds, "zone_id", "scale")
    assert s.kind == "frames" and s.n == 62 and s.xname == "zone_id"
    assert "62 frames" in s.description()


def test_profile_and_hkl_navigation(jana_ds):
    hkl = most_measured_hkl(jana_ds)
    s = profile_series(jana_ds, hkl)
    assert s.n >= 2 and np.all(np.diff(s.x) >= 0) and len(s.point_labels) == s.n
    items = hkl_list(jana_ds)
    assert items == sorted(items) and next_hkl(jana_ds, items[0]) == items[1]
    assert next_hkl(jana_ds, items[-1]) == items[0]                         # wraps around
    assert next_hkl(jana_ds, (99, 99, 99)) == items[0]
    zone = int(s.point_labels[0])
    only = profile_series(jana_ds, hkl, zone=zone)
    assert only.n == 1
    with pytest.raises(PlotError, match="has no values"):
        profile_series(jana_ds, (99, 99, 99))
    assert parse_hkl("4, 2 0") == (4, 2, 0)
    with pytest.raises(PlotError):
        parse_hkl("4 2")


# ------------------------------------------------------------------ figure builders
def test_figure_builders_return_figures(jana_ds, cif_ds, tmp_path):
    from matplotlib.figure import Figure
    from dynrocked.plotting import frames_figure, profile_figure, reflections_figure
    one = reflections_figure([jana_ds], "Fo", "Fc")
    assert isinstance(one, Figure)
    ax = one.axes[0]
    assert ax.get_xlabel() == "Fo" and ax.get_ylabel() == "Fc" and ax.get_legend() is None   # one series: no legend
    two = reflections_figure([jana_ds, cif_ds], "Sg", "Io", theme="dark", logy=True, bin=10)
    ax = two.axes[0]
    assert ax.get_legend() is not None and len(ax.lines) == 2 and ax.get_yscale() == "log"
    assert two.get_facecolor() != one.get_facecolor()                            # dark surface differs
    fr = frames_figure([jana_ds, cif_ds], "alpha", "scale")
    assert len(fr.axes[0].lines) == 2
    pr = profile_figure(jana_ds, most_measured_hkl(jana_ds))
    pr.savefig(tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_figure_can_be_redrawn_into_existing_figure(jana_ds):
    from matplotlib.figure import Figure
    from dynrocked.plotting import series_figure
    fig = Figure()
    s = reflection_series(jana_ds, "Fo", "Fc")
    assert series_figure([s], figure=fig) is fig
    series_figure([s, s], figure=fig, theme="dark")
    assert len(fig.axes) == 1                                                    # cleared, not stacked


# ------------------------------------------------------------------ command line
def test_cli_writes_png(tmp_path, capsys):
    out = tmp_path / "sub" / "fofc.png"
    assert main(["plot", "reflections", JANA, "-x", "Fo", "-y", "Fc", "-w", "g 0 1.3", "-o", str(out),
                 "--dpi", "60"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Wrote" in capsys.readouterr().out


def test_cli_plot_variants(tmp_path, capsys):
    assert main(["plot", "frames", JANA, CIF, "--all-blocks", "-x", "alpha", "-y", "scale", "-o",
                 str(tmp_path / "f.svg"), "--theme", "dark", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["series"]) == 2 and (tmp_path / "f.svg").read_text(encoding="utf-8").lstrip().startswith(("<?xml", "<svg"))
    # the cif_pets block has no Rall: with --all-blocks it is skipped (with a warning), the other block is drawn
    assert main(["plot", "frames", JANA, CIF, "--all-blocks", "-x", "alpha", "-y", "Rall", "-o",
                 str(tmp_path / "g.png"), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["series"]) == 1
    assert main(["plot", "frames", JANA, CIF, "--block", "2", "-x", "alpha", "-y", "Rall", "-o",
                 str(tmp_path / "h.png")]) == 1
    assert main(["plot", "reflections", JANA, "-x", "g", "-y", R_FACTOR, "--bin", "100", "--logy",
                 "--ymin", "0.01", "--ymax", "0.5", "-o", str(tmp_path / "r.png")]) == 0
    s = Session()
    s.load(JANA)
    hkl = " ".join(map(str, most_measured_hkl(s.datasets[1])))
    assert main(["plot", "profile", JANA, "--hkl", hkl, "-o", str(tmp_path / "p.png")]) == 0


def test_cli_plot_errors_are_reported(tmp_path, capsys):
    assert main(["plot", "reflections", JANA, "-y", "nope", "-o", str(tmp_path / "x.png")]) == 1
    assert "no column 'nope'" in capsys.readouterr().err
    assert main(["plot", "profile", JANA, "--hkl", "a b c", "-o", str(tmp_path / "x.png")]) == 1
    assert main(["plot", "reflections", JANA, "-o", str(tmp_path / "x.unknown")]) == 1
    assert not (tmp_path / "x.png").exists()
    with pytest.raises(SystemExit):                                              # --output is required
        main(["plot", "reflections", JANA])


def test_listing_tools_does_not_import_matplotlib():
    code = ("import sys, dynrocked.cli.main as m; m.main(['tools']); "
            "sys.exit(1 if 'matplotlib' in sys.modules else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(TEST_DATA.parent / "src")})
    assert res.returncode == 0, res.stdout + res.stderr
    assert "plot reflections" in res.stdout
