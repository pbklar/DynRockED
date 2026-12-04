"""PETS2 tools: Laue classes and centrings, the cell list, satellites in cif_pets, combined completeness
(checked against the PETS2 statistics of the L-alanine workshop job), Aperpixel and the data-reduction tracker."""
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import pytest

from dynrocked import Session
from dynrocked.cli.main import main
from dynrocked.core import particles as pt
from dynrocked.io import pts as ptsio
from dynrocked.io.pets import read_cif_pets, write_cif_pets
from dynrocked.ops import calculators as calc
from dynrocked.ops import tracker as tr
from dynrocked.ops.completeness import (cell_warnings, combined_completeness, read_pets_reflections, shells_text,
                                    summary_text)
from dynrocked.ops.merged_stats import shell_edges
from dynrocked.ops.pointgroups import (LAUE_CLASSES, ideal_cell, laue_from_number, laue_rotations, laue_symmetry)
from dynrocked.ops.symmetry import dstar, equivalent_key, reciprocal_matrices, systematic_absences
from dynrocked.tools import discover

from conftest import TEST_DATA

ALA = TEST_DATA / "L-alanine" / "L-alanine_3DED.pts2"
E21 = TEST_DATA / "e21-crot-030_dead.pts2"
needs_git = pytest.mark.skipif(not tr.git_available(), reason="git not installed")


# ------------------------------------------------------------------ Laue classes
def test_laue_classes_as_numbered_by_pets2():
    orders = {"-1": 2, "2/m": 4, "112/m": 4, "2/m11": 4, "mmm": 8, "4/m": 8, "4/mmm": 16, "-3": 6, "-31m": 12,
              "-3m1": 12, "6/m": 12, "6/mmm": 24, "m-3": 24, "m-3m": 48}
    assert {l: len(laue_rotations(l)) for l in LAUE_CLASSES} == orders
    assert (laue_from_number(5), laue_from_number(10), laue_from_number(3), laue_from_number(0)) == \
        ("mmm", "-3m1", "112/m", None)
    with pytest.raises(ValueError):
        laue_rotations("622")


def test_equivalents_and_centring():
    sym = laue_symmetry("-3m1", "P", (4.91, 4.91, 5.40, 90, 90, 120))
    mats = reciprocal_matrices(sym)
    orbit = {tuple(int(v) for v in m @ np.array([1, 0, 0])) for m in mats}
    assert orbit == {(1, 0, 0), (0, -1, 0), (-1, 1, 0), (-1, 0, 0), (0, 1, 0), (1, -1, 0)}      # hkil: 10-10 family
    assert np.allclose(dstar(np.array(sorted(orbit)), sym.cell), dstar(np.array([[1, 0, 0]]), sym.cell))
    k = equivalent_key(np.array([[1, 0, 2], [0, -1, 2], [-1, 1, 2], [1, 1, 2]]), mats)
    assert len(set(k[:3])) == 1 and k[3] != k[0]                       # 3-fold; 112 is another form
    mono = reciprocal_matrices(laue_symmetry("2/m", "P", (5, 6, 7, 90, 100, 90)))
    k = equivalent_key(np.array([[1, 2, 3], [-1, 2, -3], [1, -2, 3], [-1, 2, 3]]), mono)
    assert k[0] == k[1] == k[2] != k[3]                                # b unique
    body = laue_symmetry("mmm", "I")
    assert systematic_absences(np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]), body).tolist() == [True, False, True]
    rhomb = laue_symmetry("-3m1", "R", (5, 5, 14, 90, 90, 120))
    assert systematic_absences(np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]]), rhomb).tolist() == [False, True, False]
    with pytest.raises(ValueError):
        laue_symmetry("mmm", "X")
    assert ideal_cell((5.0, 5.2, 7, 90.1, 89.9, 119.0), "6/mmm") == (5.1, 5.1, 7, 90.0, 90.0, 120.0)
    assert ideal_cell((5.0, 5.3, 5.6, 90.1, 89.9, 90.2), "m-3m")[:3] == pytest.approx((5.3, 5.3, 5.3))
    assert ideal_cell((5, 6, 7, 91, 100, 92), "2/m") == (5, 6, 7, 90.0, 100, 90.0)


def test_shell_edges():
    assert shell_edges(2.0, 4, "width")[:4].tolist() == [0, 0.5, 1.0, 1.5]
    vol = shell_edges(1.4, 10, "volume")
    assert vol[1] == pytest.approx(0.650, abs=1e-3) and vol[2] == pytest.approx(0.819, abs=1e-3)   # as in PETS2
    with pytest.raises(ValueError):
        shell_edges(1, 3, "nope")


# ------------------------------------------------------------------ cell list, Laue class, satellites
CELL_LIST = """celllist
cellItem active
name Cell 2
ubmatrix
 -0.097573  0.005394 -0.231090
 -0.087527  0.001185  0.258249
  0.004914  0.128898  0.007895
celldir
 -0.744120  0.043107 -0.667032
 -0.667007  0.008031  0.744732
  0.037254  0.999038  0.021047
cell    7.6239    7.7510    2.8849   90.100   89.977   90.012
cellsu    0.0010    0.0036    0.0004    0.021    0.011    0.021
qvec  0.2873 -0.0039  0.5003
cellSymmetry       a
cellCentering       C
endCellItem
endcelllist
"""


def test_cell_items_from_pts2_and_celllist(tmp_path):
    items = ptsio.read_cell_items(CELL_LIST)
    assert len(items) == 1 and items[0].name == "Cell 2" and items[0].centering == "C"
    assert items[0].ub[1].tolist() == [-0.087527, 0.001185, 0.258249] and items[0].qvec == (0.2873, -0.0039, 0.5003)
    job = tmp_path / "m.pts2"
    job.write_text(E21.read_text(encoding="utf-8") + "\n" + CELL_LIST, encoding="utf-8")
    ds, = ptsio.load_pts(job)
    assert ds.meta.cell[:3] == (7.6239, 7.7510, 2.8849) and ds.meta.om.shape == (3, 3)
    assert ds.meta.info["centering"] == "C" and ds.meta.info["laue"] == "mmm"
    ds, = ptsio.load_pts(ALA)                                          # older PETS2: <job>_petsdata/<job>.celllist
    assert ds.meta.cell == (5.7732, 5.9525, 12.2466, 90.0, 90.0, 90.0) and ds.meta.info["centering"] == "P"
    assert ds.meta.info["files"]["logfi"][0].endswith("L-alanine_3DED.logfi")
    assert ptsio.kinematic_cif_pets(ALA).name == "L-alanine_3DED.cif_pets"
    assert ptsio.kinematic_cif_pets(E21).name == "e21-crot-030_dead_dyn.cif_pets"     # only the _dyn file
    assert ptsio.cell_item(E21) is None and ptsio.load_pts(E21)[0].meta.om is None


MODULATED = """data_pets
_cell_length_a        7.62392(104)
_cell_length_b        7.75100(358)
_cell_length_c        2.88485(40)
_cell_angle_alpha   90.10004(2112)
_cell_angle_beta    89.97742(1114)
_cell_angle_gamma   90.01237(2071)
loop_
_cell_wave_vector_seq_id
_cell_wave_vector_x
_cell_wave_vector_y
_cell_wave_vector_z

_diffrn_radiation_wavelength 0.03350
_diffrn_orient_matrix_UB_11 -0.09757
_diffrn_orient_matrix_UB_12  0.00539
_diffrn_orient_matrix_UB_13 -0.23109
_diffrn_orient_matrix_UB_21 -0.08753
_diffrn_orient_matrix_UB_22  0.00119
_diffrn_orient_matrix_UB_23  0.25825
_diffrn_orient_matrix_UB_31  0.00491
_diffrn_orient_matrix_UB_32  0.12890
_diffrn_orient_matrix_UB_33  0.00790

loop_
_diffrn_zone_axis_id
_diffrn_zone_axis_u
_diffrn_zone_axis_v
_diffrn_zone_axis_w
_diffrn_zone_axis_precession_angle
_diffrn_zone_axis_alpha
_diffrn_zone_axis_beta
   1  0.35587  0.33553 -1.00000        1.000   -56.172    -0.380
   2  0.35754  0.34218 -1.00000        1.000   -55.707    -0.219

loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_index_m_1
_refln_intensity_meas
_refln_intensity_sigma
_refln_zone_axis_id
  -3  -2  -1   0       99.63      13.02     1
  -3  -2   0   1      -22.23      19.88     1
   2  -1  -1   0       21.12       8.97     2
   2  -1  -1  -1       82.12      21.03     2
"""


def test_cif_pets_with_satellites_and_without_omega(tmp_path):
    f = tmp_path / "mod.cif_pets"
    f.write_text(MODULATED)
    ds = read_cif_pets(f)
    assert list(ds.reflections.columns)[:4] == ["h", "k", "l", "m1"] and ds.reflections["m1"].tolist() == [0, 1, 0, -1]
    assert (ds.frames["omega"] == 0).all() and ds.meta.wavelength == 0.0335 and ds.meta.om[1, 2] == 0.25825
    out = write_cif_pets(ds, tmp_path / "back.cif_pets")
    assert "_refln_index_m_1" in out.read_text() and read_cif_pets(out).reflections["m1"].tolist() == [0, 1, 0, -1]
    one = read_pets_reflections(f)
    assert one.satellites == 2 and len(one.reflections) == 2 and one.cell[0] == 7.62392


# ------------------------------------------------------------------ completeness
def test_completeness_matches_pets2_statistics():
    s = read_pets_reflections(ALA)
    assert (s.laue, s.centering, s.dstar_max, s.dynamic) == ("mmm", "P", 2.0, False)
    res = combined_completeness([s])
    total = res.shells.iloc[-1]
    # PETS2 logfi: 0.00-2.00  Inf.-0.50  1036  1145  2055  0.56  3.01
    assert (total.n_obs, total.n_unique) == (1036, 1145) and total.redundancy == pytest.approx(3.01, abs=0.005)
    assert total.n_possible == pytest.approx(2055, abs=10) and res.completeness == pytest.approx(0.557, abs=0.003)
    assert res.shells.iloc[:-1]["n_possible"].sum() == total.n_possible
    assert "0.00-2.00" in shells_text(res) and "L-alanine_3DED" in summary_text(res)


def test_combined_completeness_of_split_data(tmp_path):
    ds = read_cif_pets(TEST_DATA / "L-alanine" / "L-alanine_3DED.cif_pets")
    folder = tmp_path / "jobs"
    paths = []
    for name, sel in (("a", ds.reflections["zone_id"] % 2 == 0), ("b", ds.reflections["zone_id"] % 2 == 1)):
        (folder / name).mkdir(parents=True)
        part = ds.copy()
        part.reflections = ds.reflections[sel].reset_index(drop=True)
        write_cif_pets(part, folder / name / f"{name}.cif_pets")
        shutil.copy(ALA, folder / name / f"{name}.pts2")
        paths.append(folder / name / f"{name}.pts2")
    sets = [read_pets_reflections(p) for p in paths]
    res = combined_completeness(sets, shells=5)
    alone = res.summary.set_index("data set")
    assert res.completeness > alone["completeness"].max() and (res.shells["completeness"] <= 1 + 1e-12).all()
    assert alone.loc["a", "only here"] + alone.loc["b", "only here"] <= res.shells.iloc[-1]["n_unique"]
    assert (alone["unique"] - alone["only here"]).nunique() == 1          # what both share
    full = combined_completeness([read_pets_reflections(ALA)], shells=5)
    assert res.shells.iloc[-1]["n_unique"] == full.shells.iloc[-1]["n_unique"]  # the halves add up to the whole
    low = combined_completeness(sets, laue="-1", centering="P", dstar_max=1.0, shells=3, spacing="width")
    assert low.laue == "-1" and low.dstar_max == 1.0 and "PETS2 used mmm" in " ".join(low.notes)
    other = sets[1]
    other.cell = (6.5, 5.95, 12.2, 90, 90, 90)
    assert cell_warnings(sets) and "differs" in cell_warnings(sets)[0]
    with pytest.raises(ValueError):
        combined_completeness([])
    lonely = tmp_path / "lonely.pts2"
    shutil.copy(E21, lonely)
    with pytest.raises(FileNotFoundError, match="finalize the integration"):
        read_pets_reflections(lonely)


def test_cli_completeness(tmp_path, capsys):
    out, png = tmp_path / "c.csv", tmp_path / "c.png"
    assert main(["pets", "completeness", str(ALA), "-n", "4", "-o", str(out), "--plot", str(png), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["laue"] == "mmm" and data["completeness"] == pytest.approx(0.557, abs=0.003)
    assert len(data["shells"]) == 5 and png.stat().st_size > 1000
    assert "completeness L-alanine_3DED" in pd.read_csv(out).columns
    assert main(["pets", "completeness", str(E21), "--laue", "-1"]) == 0          # _dyn.cif_pets only
    assert "redundancy is inflated" in capsys.readouterr().out
    assert main(["pets", "completeness"]) == 1
    with pytest.raises(SystemExit):
        main(["pets", "completeness", str(ALA), "--laue", "622"])                  # not a Laue class


def test_completeness_tool_uses_loaded_jobs(capsys):
    s = Session()
    s.load(ALA)
    spec = discover().get("pets/completeness")
    res = spec.run(s, spec.params_cls())
    assert res.data["completeness"] == pytest.approx(0.557, abs=0.003) and not spec.gui


# ------------------------------------------------------------------ Aperpixel
def test_aperpixel_rows_and_tool(capsys):
    rows = calc.aperpixel_rows(55, 830, pt.electron_wavelength(200), 1, 0.005284, 4.8674, 5.65)
    values = {r[0]: r[1] for r in rows}
    assert values["Aperpixel = p / (λ L)"] == "0.002642217"
    assert values["Corrected Aperpixel = Aperpixel · a(PETS2) / a(reference)"] == "0.004552096"   # the notebook
    assert calc.aperpixel_rows(75, 600, 0.0251, 2)[1] == ("Pixel size of the stored images", "150", "µm")
    with pytest.raises(ValueError):
        calc.aperpixel_rows(55, 600, 0.0251, 1, None, 4.8, 5.6)          # correction needs the current value
    assert pt.electron_wavelength(300) == pytest.approx(0.0196875, rel=1e-5)
    assert pt.camera_length_for(pt.sampling_per_pixel(55, 600, 0.0251), 55, 0.0251) == pytest.approx(600)
    assert main(["pets", "aperpixel", "-L", "600", "-c", "quadro", "-w", "0.0251", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["aperpixel"] == pytest.approx(75e-3 / (0.0251 * 600))
    assert main(["pets", "aperpixel", "-L", "600", "-U", "200", "-w", "0.02"]) == 1     # both
    with pytest.raises(SystemExit):
        main(["pets", "aperpixel", "-c", "nope", "-L", "1"])
    s = Session()
    bid, = s.load(ALA)
    spec = discover().get("pets/aperpixel")
    pre = spec.prefill(s, bid)
    assert pre["wavelength"] == pytest.approx(0.0251) and pre["a_pets"] == pytest.approx(5.7732)
    assert "aperpixel" in pre and spec.formats == ("pets2",)


# ------------------------------------------------------------------ tracker
LOGFI = """Finalize integration
Info: Estimated Laue class: mmm

Statistics for Laue class mmm
 d*-range    d-range  Nobs  Nall  Nthr  compl.  rdnd.     I/s Rint(obs) Rint(all)
0.00-1.40  Inf.-0.71  {nobs}  1364  1896    0.72   2.79    4.94     12.87     13.47

Details:
lots of details
"""


LOGFI_CC = """Finalize integration
Estimated Laue class: mmm

Statistics for Laue class mmm
 d*-range    d-range  Nobs  Nall  Nthr  compl.  rdnd.I/s(cnt)I/s(erm) Rint(obs) Rint(all)   CC1/2
0.00-0.57   Inf-1.77    12    17    33   0.515   2.41   52.46    5.97     17.55     17.99   95.86
0.57-1.70  1.77-0.59    22    31    45   0.689   3.32   80.02    6.05     10.53     10.73   97.72
 -----------------------------------------------------------------------------------------------
0.00-1.70  Inf.-0.59   {nobs}   406   559   0.726   3.72   24.37    4.62     15.69     17.11   96.01

--------
Details:
"""


def _job(tmp_path, nobs=1214):
    job = tmp_path / "job"
    logs = job / "job_petsdata" / "logs"
    logs.mkdir(parents=True)
    (job / "job.pts2").write_text(E21.read_text(encoding="utf-8") + CELL_LIST.replace("active", "primary"),
                                  encoding="utf-8")
    (logs / "job.logfi").write_text(LOGFI.format(nobs=nobs))
    (logs / "job.logfi.html").write_text("<html/>")
    (job / "job_petsdata" / "job.cml").write_text("cml")
    (job / "job_petsdata" / "frame.tif").write_text("image")
    (job / "job.cif_pets").write_text("big")
    return job


def test_tracker_parsers():
    assert tr.pts2_cell_lines(CELL_LIST.replace("active", "primary"))[0].startswith("cell    7.6239")
    st = tr.logfi_stats(LOGFI.format(nobs=1214))
    assert (st["estimated"], st["laue"]) == ("mmm", "mmm") and st["total"].startswith("0.00-1.40")
    assert tr.logfi_upper(LOGFI.format(nobs=1)).endswith("13.47")
    v = tr.total_values(st["total"])
    assert (v["Nobs"], v["Nthr"], v["completeness"], v["Rint_obs"]) == (1214, 1896, 0.72, 12.87)
    assert tr.total_values("")["Nobs"] is None and tr.note_of("Snapshot x: 1 change(s) - my note") == "my note"
    assert v["Rint_all"] == 13.47 and v["CC12"] is None and st["columns"].startswith("d*-range")
    assert tr.total_values(st["total"], st["columns"]) == v


def test_tracker_values_with_cc12():
    """Layout of PETS2 versions with I/s(cnt), I/s(erm) and CC1/2 (header names glued together)."""
    text = LOGFI_CC.format(nobs=213)
    st = tr.logfi_stats(text)
    assert len(st["block"]) == 6 and st["total"].startswith("0.00-1.70")
    v = tr.total_values(st["total"], st["columns"])
    assert (v["Nobs"], v["completeness"], v["Rint_obs"], v["Rint_all"], v["CC12"]) == (213, 0.726, 15.69, 17.11, 96.01)
    assert tr.total_values(st["total"]) == v                                        # 12 values without header
    eleven = "0.00-1.70  Inf.-0.59   213   406   559   0.726   3.72   24.37     15.69     17.11   96.01"
    assert tr.total_values(eleven)["Rint_obs"] is None                              # ambiguous without header
    assert tr.total_values(eleven, "d*-range ... I/s Rint(obs) Rint(all)   CC1/2")["CC12"] == 96.01


@needs_git
def test_tracker_snapshots_history_compare(tmp_path):
    job = _job(tmp_path)
    repo = tr.Repo(job)
    assert not repo.exists and tr.history(repo) == []
    first = tr.snapshot(repo, "first")
    assert first.committed and first.number == 1 and first.files == 3            # pts2, cml, logfi (no html, tif, cif_pets)
    assert "job.cif_pets" not in first.changes and "Estimated Laue class: mmm | statistics for: mmm" in first.info
    assert not tr.snapshot(repo).changes                                        # nothing changed
    (job / "job_petsdata" / "logs" / "job.logfi").write_text(LOGFI.format(nobs=1300))
    assert tr.snapshot(repo, dry=True).changes.startswith("M") and len(repo.commits()) == 1
    tr.snapshot(repo, "better")
    snaps = tr.history(repo)
    assert [s.number for s in snaps] == [1, 2] and tr.note_of(snaps[1].subject) == "better"
    assert snaps[1].estimated == "mmm" and tr.total_values(snaps[1].total)["Nobs"] == 1300
    assert snaps[1].columns.startswith("d*-range") and snaps[1].values()["Rint_all"] == 13.47
    (job / "job_petsdata" / "logs" / "job.logfi").write_text(LOGFI_CC.format(nobs=213))
    tr.snapshot(repo, "with CC1/2")
    third = tr.history(repo)[2]
    assert third.values()["CC12"] == 96.01 and "CC1/2" in third.columns
    full = tr.stats_text(repo, "3")
    assert "0.57-1.70" in full and full.count("\n") >= 6 and "Details" not in full     # every shell, not one row
    assert "1214" in tr.stats_text(repo, snaps[0].hash)
    cmp = tr.compare(repo)
    assert [r.label for r in cmp.rows] == ["#1", "#2", "#3"] and cmp.header.startswith("d*-range")
    (job / "job_petsdata" / "logs" / "job.logfi").write_text(LOGFI.format(nobs=1400))
    assert tr.compare(repo).rows[-1].label == "work"
    assert "1214" in tr.show_log(repo, "1") and "1400" in tr.show_log(repo) and "Details" not in tr.show_log(repo)
    assert tr.log_text(repo).startswith("=== #3")
    with pytest.raises(tr.TrackerError):
        tr.show_log(repo, "7")
    assert "job.cif_pets" in tr.snapshot(repo, track_cif_pets=True).changes
    assert f"/{tr.GIT_SUBDIR}/" in (job / tr.GIT_SUBDIR / "info" / "exclude").read_text().splitlines()
    with pytest.raises(tr.TrackerError):
        tr.Repo(tmp_path / "missing")


def test_pts_watcher(tmp_path):
    job = _job(tmp_path)
    w = tr.PtsWatcher(job, settle=5)
    assert w.check() == []
    pts = job / "job.pts2"
    pts.write_text(pts.read_text() + "\n# saved again\n")
    now = time.time()
    os.utime(pts, (now, now))
    assert w.check(now + 1) == []                       # PETS2 may still be writing
    assert w.check(now + 10) == ["job.pts2"] and w.check(now + 20) == []


@needs_git
def test_cli_track(tmp_path, capsys):
    job = _job(tmp_path)
    assert main(["pets", "track", str(job), "--log"]) == 1                     # no snapshots yet
    assert main(["pets", "track", str(job), "-m", "start"]) == 0
    assert "Committed snapshot 1" in capsys.readouterr().out
    assert main(["pets", "track", str(job), "--status"]) == 0 and "No changes" in capsys.readouterr().out
    assert main(["pets", "track", str(job), "--log", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["snapshots"][0]["estimated"] == "mmm"
    assert main(["pets", "track", str(job), "--compare"]) == 0 and "Overview" in capsys.readouterr().out
    assert main(["pets", "track", str(job), "--show-log", "--rev", "1"]) == 0
    assert main(["pets", "track", str(job), "--log", "--compare"]) == 1
    assert not discover().get("pets/track").gui
