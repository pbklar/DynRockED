"""Rocking-curve simulator: job writing, .allint reading, the block made from them (JANA itself is not needed: the
.allint files are simulated)."""
import json
import shutil

import numpy as np
import pytest

from dynrocked import Session
from dynrocked.cli.main import main
from dynrocked.io.jana import read_m42
from dynrocked.io.rocking import (RockingJob, jana9, prepare_rocking_job, read_allint, refinement_cycles,
                              set_refinement_cycles, simulated_job_path)
from dynrocked.ops.pipeline import prepare
from dynrocked.ops.rocking import profiles_csv, read_rocking_curves, rocking_dataset

from conftest import TEST_DATA


@pytest.fixture
def job_dir(tmp_path):
    for ext in (".m40", ".m42", ".m50", ".m90", ".m95"):
        shutil.copy(TEST_DATA / f"6-Lens{ext}", tmp_path / f"6-Lens{ext}")
    return tmp_path


def test_jana9_fills_nine_characters():
    assert jana9(1.35) == " 1.350000" and jana9(-57.766) == "-57.76600" and jana9(0) == " 0.000000"
    assert all(len(jana9(v)) == 9 for v in (-0.79472, 2321.388, 39.78905, -1e-7, 123456.7))
    assert float(jana9(2321.388)) == pytest.approx(2321.388, abs=1e-3)
    with pytest.raises(ValueError):
        jana9(1e12)


def test_set_refinement_cycles_changes_only_the_refine_block():
    text = "cycles 5 elsewhere\nrefine\n  cycles 8 fsquare 0 sinlim 1\nend refine\n"
    assert set_refinement_cycles(text) == "cycles 5 elsewhere\nrefine\n  cycles 0 fsquare 0 sinlim 1\nend refine\n"


def test_set_refinement_cycles_adds_what_is_missing():
    no_cycles = "x\r\nrefine\r\n  fixed all *\r\nend refine\r\nfourier\r\n"
    assert set_refinement_cycles(no_cycles) == "x\r\nrefine\r\n  cycles 0\r\n  fixed all *\r\nend refine\r\nfourier\r\n"
    assert set_refinement_cycles("cell 1 2 3\n") == "cell 1 2 3\nrefine\n  cycles 0\nend refine\n"
    assert set_refinement_cycles("cell 1 2 3") == "cell 1 2 3\nrefine\n  cycles 0\nend refine\n"
    m50 = (TEST_DATA / "6-Lens.m50").read_text()
    assert refinement_cycles(m50) == 8 and refinement_cycles(set_refinement_cycles(m50)) == 0
    assert refinement_cycles("cell 1 2 3\n") is None


def test_simulated_job_names():
    assert simulated_job_path(TEST_DATA / "1TET-0.m40", 1, 10).name == "1TET-0_RCb1f10.m42"
    assert simulated_job_path(TEST_DATA / "1TET-0_RCb1f10.m42", 2, 3).name == "1TET-0_RCb1f10.m42"   # already simulated
    job = RockingJob(source="1TET-0.m42", job=str(TEST_DATA / "1TET-0_RCb1f10.m42"), block=1, frame=10, steps=100,
                     geometry="continuous", wavelength=0.025, om=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], alpha=0, beta=0,
                     phi=0.5, ed_phi=0, ed_theta=0, rsg_max=1, dsg_min=0)
    assert job.allint_file(1).name == "1TET-0_RCb1f10_001.allint"
    assert job.allint_file(100).name == "1TET-0_RCb1f10_100.allint"


# ------------------------------------------------------------------ prepare
def test_prepare_writes_a_consistent_job(job_dir):
    job = prepare_rocking_job(job_dir / "6-Lens.m42", block=1, frame=10, steps=7)
    new = job_dir / "6-Lens_RCb1f10"
    for ext in (".m40", ".m42", ".m50", ".m90", ".m95", ".rc.json"):
        assert new.with_suffix(ext).exists() if ext != ".rc.json" else (job_dir / "6-Lens_RCb1f10.rc.json").exists()
    for ext in (".m40", ".m90", ".m95"):                                     # copied unchanged
        assert new.with_suffix(ext).read_bytes() == (job_dir / f"6-Lens{ext}").read_bytes()
    m50 = new.with_suffix(".m50").read_text()
    assert "cycles 0 " in m50 and "cycles 8" not in m50
    assert m50.replace("cycles 0 ", "cycles 8 ") == (job_dir / "6-Lens.m50").read_text()

    header = new.with_suffix(".m42").read_text().splitlines()
    assert header[0] == "commands thicknessstep 50 saveallint"              # unknown/new keywords are kept
    assert "nzones 7 intsteps 1" in header and "mosaicity 0 isotropic 0" in header
    assert "threads 12 tiltcorr 1 iedt 1 thickmodel 3" in header
    assert "omega 0 gmax 1.5 sca 1.9 sgmax 0.01 sgmaxr 0.1 csgmaxr 1.001 dsgmin -0.0001" in header

    parsed = read_m42(new.with_suffix(".m42"))
    src = read_m42(job_dir / "6-Lens.m42")
    frames = parsed["frames"]
    assert frames["zone_id"] == list(range(1, 8)) and parsed["config"]["nzones"] == [7]
    alpha0, phi0 = src["frames"]["alpha"][9], src["frames"]["phi"][9]
    np.testing.assert_allclose(frames["alpha"], np.linspace(alpha0 - phi0, alpha0 + phi0, 7), atol=1e-5)
    assert set(frames["beta"]) == {src["frames"]["beta"][9]} and set(frames["phi"]) == {0.0}
    for key in ("u", "v", "w", "scale", "thickness", "EDphi", "EDtheta"):    # everything else from the frame
        assert set(frames[key]) == {src["frames"][key][9]}, key
    assert set(frames["in_refinement"]) == {1}
    # the new m42 is a valid m42 for dynrocked itself
    s = Session()
    s.load(new.with_suffix(".m42"))
    assert len(s.datasets[1].frames) == 7

    back = RockingJob.load(new.with_suffix(".m42"))
    assert back == job and back.geometry == "continuous" and back.wavelength == pytest.approx(0.02508)
    assert back.steps == 7 and back.frame == 10 and back.allint_file(3).name == "6-Lens_RCb1f10_003.allint"


def test_default_steps_come_from_intsteps(job_dir):
    assert prepare_rocking_job(job_dir / "6-Lens.m42", frame=1).steps == 150


def test_precession_geometry_samples_a_circle(job_dir):
    text = (job_dir / "6-Lens.m42").read_text().replace("tiltcorr 1 iedt 1", "tiltcorr 1 iedt 0")
    (job_dir / "6-Lens.m42").write_text(text)
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=5, steps=12)
    assert job.geometry == "precession"
    frames = read_m42(job.job)["frames"]
    da, db = np.array(frames["alpha"]) - job.alpha, np.array(frames["beta"]) - job.beta
    np.testing.assert_allclose(np.hypot(da, db), job.phi, atol=1e-4)
    assert len(set(np.round(da, 3))) > 6                                      # really goes round


def test_prepare_errors(job_dir):
    with pytest.raises(ValueError, match="frame 63 does not exist"):
        prepare_rocking_job(job_dir / "6-Lens.m42", frame=63)
    with pytest.raises(ValueError, match="block 2 does not exist"):
        prepare_rocking_job(job_dir / "6-Lens.m42", block=2, frame=1)
    with pytest.raises(ValueError, match="at least 2"):
        prepare_rocking_job(job_dir / "6-Lens.m42", frame=1, steps=1)
    (job_dir / "6-Lens.m50").unlink()
    with pytest.raises(FileNotFoundError, match="m50"):
        prepare_rocking_job(job_dir / "6-Lens.m42", frame=1, steps=3)
    with pytest.raises(FileNotFoundError):
        prepare_rocking_job(job_dir / "nothing.m42", frame=1)


# ------------------------------------------------------------------ process
def simulate_allint(job: RockingJob, jana_ds, drop_at_step=None):
    """Write the .allint files JANA would write: Gaussian rocking curves around the Bragg condition."""
    r = jana_ds.reflections[jana_ds.reflections["zone_id"] == job.frame].reset_index(drop=True)
    centre = (job.steps - 1) / 2
    for step in range(job.steps):
        lines = [f"{0:4d}{0:4d}{0:4d}{0.0:14.6f}{0.0:14.6f}"]
        for i, row in r.iterrows():
            if drop_at_step == step and i % 2:
                continue                                                 # reflection not calculated at this step
            sg = row.Sg + (step - centre) * 2e-4
            lines.append(f"{int(row.h):4d}{int(row.k):4d}{int(row.l):4d}{1000 * np.exp(-(sg / 4e-4) ** 2):14.6f}{sg:14.6f}")
        job.allint_file(step + 1).write_text("\n".join(lines) + "\n")
    return r


def test_process_reads_profiles_and_matches_dataset_geometry(job_dir, jana_ds):
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=10, steps=9)
    r = simulate_allint(job, jana_ds)
    rc = read_rocking_curves(job)
    assert len(rc.table) == len(r) and rc.intensity.shape == (len(r), 9)
    # geometry of the nominal frame: independent code path (update_geometry of the dataset)
    t = rc.table.set_index(["h", "k", "l"])
    for col in ("g", "d2x", "azimuth", "Sg", "RSg", "DSg"):
        got = t.loc[list(map(tuple, r[["h", "k", "l"]].to_numpy().tolist())), col].to_numpy()
        np.testing.assert_allclose(got, r[col].to_numpy(), rtol=1e-9, atol=1e-12, err_msg=col)
    sg, intensity = rc.profile((int(r.h[0]), int(r.k[0]), int(r.l[0])))
    assert np.all(np.diff(sg) > 0) and intensity.max() <= 1000 and np.nanargmax(intensity) in range(9)
    flags = rc.table
    assert (flags["RSg_ok"] == (flags["RSg"] <= job.rsg_max)).all() and (flags["use"] == (flags.RSg_ok & flags.DSg_ok)).all()
    assert rc.by_abs_sg()[0] == tuple(int(v) for v in flags.loc[flags["Sg"].abs().idxmin(), ["h", "k", "l"]])
    with pytest.raises(KeyError, match="not in the rocking curves"):
        rc.profile((99, 99, 99))


def test_missing_values_stay_nan_and_csv_layout(job_dir, jana_ds):
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=10, steps=4)
    r = simulate_allint(job, jana_ds, drop_at_step=2)
    rc = read_rocking_curves(job)
    assert np.isnan(rc.intensity[:, 2]).sum() == len(r) // 2 and not np.isnan(rc.intensity[:, 0]).any()
    lines = profiles_csv(rc).split("\n")
    assert lines[0] == "HKL,g,d2x,azimuth,Sg,RSg,Dsg,<RSgmax,>DSgmin,Ref?"
    n = len(r)
    assert len(lines[1].split(",")) == 10 and lines[n + 1] == "" and lines[n + 2] == ""
    first_block = lines[n + 3:n + 6]
    assert first_block[0] == f"{r.h[0]} {r.k[0]} {r.l[0]}"
    assert first_block[1].startswith(",") and len(first_block[1].split(",")) == 5      # empty column A + 4 steps
    assert ",," in profiles_csv(rc)                                                  # NaN -> empty cell


def test_read_allint_skips_zero_line_and_handles_touching_columns(tmp_path):
    f = tmp_path / "x.allint"
    f.write_text("   0   0   0      0.000000      0.000000\n -10 -12  15  0.123456E+03 -0.001234\n\n   1   2   3 1.5 0.25\n")
    hkl, i, sg = read_allint(f)
    assert hkl.tolist() == [[-10, -12, 15], [1, 2, 3]] and i.tolist() == [123.456, 1.5] and sg.tolist() == [-0.001234, 0.25]


def test_process_errors(job_dir, jana_ds):
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=10, steps=3)
    with pytest.raises(FileNotFoundError, match="run the new JANA job in Jana2006"):
        read_rocking_curves(job)
    simulate_allint(job, jana_ds)
    job.wavelength = None
    with pytest.raises(ValueError, match="wavelength unknown"):
        read_rocking_curves(job)
    assert len(read_rocking_curves(job, wavelength=0.02508).table) > 0
    with pytest.raises(FileNotFoundError, match="rocking simulate"):
        RockingJob.load(job_dir / "6-Lens.m42")


def test_rocking_dataset_is_a_block_with_icalc_only(job_dir, jana_ds):
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=10, steps=9)
    with pytest.raises(FileNotFoundError, match="9 of 9 .allint files missing.*Jana2006"):
        rocking_dataset(job)
    r = simulate_allint(job, jana_ds)
    ds = prepare(rocking_dataset(job))
    assert ds.kind == "Rocking curves" and ds.has_profiles and ds.meta.source_format == "rocking"
    assert len(ds.frames) == 9 and list(ds.frames["zone_id"]) == list(range(1, 10))
    assert ds.frames["delta_alpha"].iloc[0] == pytest.approx(-job.phi)
    assert ds.frames["delta_alpha"].iloc[-1] == pytest.approx(job.phi)
    refl = ds.reflections
    assert len(refl) == 9 * len(r) and "Io" not in refl and {"Ic", "Fc", "Sg", "Sg_frame", "g", "use"} <= set(refl)
    assert ds.meta.stats == {} and "Rall" not in ds.frames                  # no R factors without Io
    rc = read_rocking_curves(job)                                           # same numbers as the rocking tab
    hkl = rc.by_abs_sg()[0]
    one = refl[(refl.h == hkl[0]) & (refl.k == hkl[1]) & (refl.l == hkl[2])].sort_values("zone_id")
    sg, intensity = rc.profile(hkl)
    assert np.allclose(one["Ic"], intensity) and np.allclose(one["Sg"], sg)
    assert np.allclose(one["Sg_frame"], rc.table.loc[rc.index(hkl), "Sg"])


def test_figures(job_dir, jana_ds):
    from dynrocked.plotting.rocking import rocking_detail_figure, rocking_overview_figure
    job = prepare_rocking_job(job_dir / "6-Lens.m42", frame=10, steps=9)
    simulate_allint(job, jana_ds)
    rc = read_rocking_curves(job)
    fig = rocking_overview_figure(rc, 3, theme="dark")
    assert len(fig.axes) == 9 and all(len(ax.lines) == 1 for ax in fig.axes)
    hkl = rc.by_abs_sg()[0]
    detail = rocking_detail_figure(rc, hkl)
    assert detail.axes[0].get_xlabel() == "Sg (1/Å)" and len(detail.axes[0].lines) == 2     # profile + nominal Sg
    detail.savefig(job_dir / "d.png")


# ------------------------------------------------------------------ command line
def test_cli_simulate_and_load(job_dir, jana_ds, capsys):
    assert main(["rocking", "simulate", str(job_dir / "6-Lens.m40"), "-f", "10", "-n", "5", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["steps"] == 5 and data["job"].endswith("6-Lens_RCb1f10.m42")
    assert data["allint"] == ["6-Lens_RCb1f10_001.allint", "6-Lens_RCb1f10_005.allint"]
    assert refinement_cycles((job_dir / "6-Lens_RCb1f10.m50").read_text()) == 0
    assert main(["rocking", "simulate", str(job_dir / "6-Lens.m42"), "-f", "10", "-n", "5"]) == 0
    assert "Jana2006" in capsys.readouterr().out
    assert main(["rocking", "simulate", str(job_dir / "6-Lens.m42"), "-f", "10", "--load"]) == 1
    assert "Jana2006" in capsys.readouterr().err                          # no .allint files yet
    job = RockingJob.load(data["job"])
    simulate_allint(job, jana_ds)
    assert main(["rocking", "simulate", str(job_dir / "6-Lens.m42"), "-f", "10", "--load", "--json"]) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["points"] == 5 and loaded["reflections"] == len(read_rocking_curves(job).table)
    assert main(["rocking", "simulate", data["job"], "-f", "10", "--load"]) == 0          # the simulated job works too
    assert main(["rocking", "simulate", str(job_dir / "6-Lens.m42"), "-f", "99"]) == 1
    assert "frame 99 does not exist" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["rocking", "process", data["job"]])                                         # the old tool is gone


def test_rocking_simulator_spec():
    from dynrocked.tools import discover
    reg = discover()
    spec = reg.get("rocking/simulate")
    assert not spec.inputs and spec.title == "Rocking-curve simulator" and spec.formats == ("jana",)
    assert [f.name for f in spec.action_fields] == ["load"] and spec.run_label == "Write JANA job"
    assert "Jana2006" in spec.summary
    assert "rocking/process" not in reg and "rocking/prepare" not in reg
