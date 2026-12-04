"""JANA tools on the loaded job: readers (m50, ref, m40), merged R factors and shell statistics, absolute
structure, new jobs from PETS, thickness batches, frame check, CIF update."""
import json
import math
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from dynrocked.cli.main import main
from dynrocked.io.jana import read_m42, read_m83
from dynrocked.io.jana_format import jana9
from dynrocked.io.m40 import read_m40
from dynrocked.io.m50 import parse_symop, read_m50
from dynrocked.io.pets import read_cif_pets
from dynrocked.io.ref import read_ref
from dynrocked.ops import absstructure as ab
from dynrocked.ops import jana_jobs as jobs
from dynrocked.ops.merged_stats import m83_table, merged_r_factors, shell_statistics
from dynrocked.ops.symmetry import dstar, equivalent_key, possible_unique, reciprocal_matrices, systematic_absences, unpack

from conftest import TEST_DATA

CIF = str(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")


@pytest.fixture
def job(tmp_path):
    """Small copy of the 6-Lens job (m40, m42, m50, m83, ref) in a temporary folder."""
    for ext in (".m40", ".m42", ".m50", ".m83", ".ref"):
        shutil.copy(TEST_DATA / f"6-Lens{ext}", tmp_path / f"6-Lens{ext}")
    return tmp_path / "6-Lens"


@pytest.fixture(scope="module")
def m50():
    return read_m50(TEST_DATA / "6-Lens.m50")


@pytest.fixture(scope="module")
def m83():
    return read_m83(TEST_DATA / "6-Lens.m83")


# ------------------------------------------------------------------ readers
def test_jana9_matches_jana_files():
    assert [jana9(v) for v in (1.35, -57.766, 2321.388, 0, -0.79472, 39.78905)] == [
        " 1.350000", "-57.76600", " 2321.388", " 0.000000", "-0.794720", " 39.78905"]
    with pytest.raises(ValueError):
        jana9(1e12)
    text = (TEST_DATA / "6-Lens.m42").read_text().splitlines()
    first = text[16]                                          # alpha, beta, phi of frame 1 as JANA wrote them
    assert first[27:36] == jana9(-57.766) and first[45:54] == jana9(1.35)


def test_read_m50(m50):
    assert m50.cell == (5.8417, 6.90258, 21.13827, 90, 90, 90) and m50.space_group == "P212121"
    assert m50.space_group_number == 19 and m50.lattice == "P" and m50.centering == []
    assert m50.z_units == 4 and m50.formula == "C9 H11 N O3" and m50.cycles == 8
    assert len(m50.symmetry) == 4 and m50.symmetry[1].text == "-x -y+1/2 z+1/2"
    np.testing.assert_array_equal(m50.symmetry[1].rotation, np.diag([-1, -1, 1]))
    np.testing.assert_allclose(m50.symmetry[1].translation, [0, 0.5, 0.5])


def test_parse_symop_forms():
    op = parse_symop("x-y,x,z+1/6")
    np.testing.assert_array_equal(op.rotation, [[1, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert op.translation[2] == pytest.approx(1 / 6)
    assert parse_symop("-x+0.25 y z").translation[0] == pytest.approx(0.25)
    assert parse_symop("-x-0.25 y z").translation[0] == pytest.approx(0.75)               # wrapped into [0, 1)
    with pytest.raises(ValueError):
        parse_symop("x y")


def test_read_ref():
    s = read_ref(TEST_DATA / "6-Lens.ref")
    assert (s.n_all, s.n_obs, s.n_parameters) == (5932, 4912, 65) and s.complete and not s.multiblock
    assert (s.gof_obs, s.gof_all, s.r_obs, s.wr_obs, s.r_all, s.wr_all) == (2.77, 2.55, 6.90, 7.41, 7.43, 7.48)
    assert s.cycles == 4 and s.name == "6-Lens"


def test_read_ref_multiblock_and_incomplete(tmp_path):
    f = tmp_path / "m.ref"
    f.write_text("Last screen information window:\n\n" + "-" * 30 + "\n"
                 "|Overall R factors [100=70+30/20],    Damping factor:   1.0000     |\n"
                 "|GOF(obs)=  2.00    GOF(all)=  1.90                              |\n"
                 "|R(obs)=   5.00    wR(obs)=   6.00    R(all)=    7.00    wR(all)=       8.00 |\n" + "-" * 30 + "\n\n"
                 "**********************\n* R-factors overview *\n**********************\n\n"
                 "Block1 -> x\n   3    5.00   6.00   7.00   8.00    40    60   20  3.0\n"
                 "Block2 -> y\n   3    4.00   5.00   6.00   7.00    30    40   20  2.0\n")
    s = read_ref(f)
    assert s.multiblock and s.n_all == 100 and [b.label for b in s.blocks] == ["Block1", "Block2"]
    assert s.blocks[1].n_all == 40 and s.blocks[1].wr_all == 7.0
    empty = tmp_path / "e.ref"
    empty.write_text("nothing here\n")
    assert not read_ref(empty).complete


def test_read_m40():
    atoms = read_m40(TEST_DATA / "6-Lens.m40")
    assert len(atoms) == 24 and atoms[0].label == "C1" and atoms[0].xyz == pytest.approx((0.857246, 0.427069, 0.444362))
    assert len(atoms[0].adp) == 6 and atoms[0].as_tuple()[0] == "C1" and len(atoms[0].as_tuple()) == 11


# ------------------------------------------------------------------ symmetry
def test_systematic_absences_screw_axes_and_centring(m50):
    hkl = np.array([[1, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 5], [0, 0, 4], [1, 1, 0], [0, 0, 0]])
    assert systematic_absences(hkl, m50).tolist() == [True, False, True, True, False, False, False]
    body = read_m50(TEST_DATA / "6-Lens.m50")
    body.lattice, body.centering = "I", [(0.5, 0.5, 0.5)]
    body.symmetry = [parse_symop("x y z")]
    assert systematic_absences(np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]]), body).tolist() == [True, False, True, False]


def test_equivalent_reflections_match_the_old_dictionary_algorithm(m50, m83):
    hkl = m83[1][["h", "k", "l"]].to_numpy()
    mats = reciprocal_matrices(m50)
    new_key = equivalent_key(hkl, mats)
    # the algorithm of the old scripts: first reflection of a class names the class
    equiv = {}
    for h in map(tuple, hkl.tolist()):
        if h in equiv:
            continue
        for m in mats:
            equiv.setdefault(tuple(int(v) for v in m @ np.array(h)), h)
    old_class = [equiv[h] for h in map(tuple, hkl.tolist())]
    assert len(set(old_class)) == len(set(new_key.tolist())) == 2403
    # same partition: reflections share a class in one scheme iff they do in the other
    codes_old = pd.factorize(pd.Series(old_class))[0]
    codes_new = pd.factorize(pd.Series(new_key))[0]
    assert np.array_equal(codes_old, codes_new)
    assert unpack(new_key[:5]).shape == (5, 3)


def test_possible_unique_matches_brute_force(m50):
    limit = 0.45
    keys = possible_unique(m50, limit)
    mats = reciprocal_matrices(m50)
    rng = range(-4, 5)
    grid = np.array([(h, k, l) for h in rng for k in rng for l in range(-12, 13) if (h, k, l) != (0, 0, 0)])
    grid = grid[dstar(grid, m50.cell) <= limit]
    grid = grid[~systematic_absences(grid, m50)]
    assert len(keys) == len(set(equivalent_key(grid, mats).tolist()))


# ------------------------------------------------------------------ merged R factors, shells
def test_p1_r_factors_equal_jana(m50, m83):
    s = merged_r_factors(m83, m50)
    assert (s.p1.n_all, s.p1.n_obs) == (5932, 4912)
    assert 100 * s.p1.robs == pytest.approx(6.90, abs=0.005) and 100 * s.p1.rall == pytest.approx(7.43, abs=0.005)
    assert 100 * s.p1.wrall == pytest.approx(7.48, abs=0.005)               # the numbers in the .ref file
    assert (s.n_unique_p1, s.n_duplicates, s.merged.n_all) == (5911, 21, 2403)


def test_merged_r_factors_equal_the_old_algorithm(m50, m83):
    """MRobs/MRall/MwRall computed with plain python loops as in M83_RRR.py."""
    df = m83_table(m83)
    mats = [np.rint(np.linalg.inv(op.rotation.T)).astype(int) for op in m50.symmetry]
    equiv, groups = {}, {}
    for h in map(tuple, df[["h", "k", "l"]].to_numpy().tolist()):
        if h not in equiv:
            groups[h] = []
            for m in mats:
                equiv.setdefault(tuple(int(v) for v in m @ np.array(h)), h)
    for h, io, ic, sg in zip(map(tuple, df[["h", "k", "l"]].to_numpy().tolist()), df["Io"], df["Ic"], df["Isigma"]):
        groups[equiv[h]].append((io, ic, sg))
    iom = np.array([sum(g[0] for g in v) / len(v) for v in groups.values()])
    icm = np.array([sum(g[1] for g in v) / len(v) for v in groups.values()])
    ism = np.array([math.sqrt(sum(g[2] ** 2 for g in v)) / len(v) for v in groups.values()])
    fo = np.sqrt(np.where(iom < 0, 0, iom))
    fc = np.sqrt(icm)
    fs = np.where(iom >= 0.01 * ism, ism / (2 * np.sqrt(np.abs(iom) + (iom == 0))), 5 * np.sqrt(ism))
    w = 1 / np.sqrt(fs ** 2 + 0.01 ** 2 * fo ** 2)
    obs = iom > 3 * ism
    expected = (abs(fo[obs] - fc[obs]).sum() / abs(fo[obs]).sum(), abs(fo - fc).sum() / abs(fo).sum(),
                math.sqrt(((w * (fo - fc)) ** 2).sum() / ((w * fo) ** 2).sum()))
    s = merged_r_factors(m83, m50)
    assert (s.mrobs, s.mrall, s.mwrall) == pytest.approx(expected, rel=1e-9)
    unit = merged_r_factors(m83, m50, unit_weight=True)
    assert unit.mwrall != s.mwrall and unit.mrall == s.mrall
    assert merged_r_factors(m83, m50, friedel=True).merged.n_all < s.merged.n_all


def test_shell_statistics(m50, m83):
    df = m83_table(m83)
    t = shell_statistics(df, m50, shells=5)
    assert list(t["shell"]) == ["1", "2", "3", "4", "5", "all"]
    allrow = t.iloc[-1]
    absent = int(systematic_absences(df[["h", "k", "l"]].to_numpy(), m50).sum())
    assert allrow.n_reflections == len(df) - absent == t.iloc[:-1]["n_reflections"].sum()
    assert allrow.n_unique == 2403 and 0.9 < allrow.completeness <= 1.0
    assert (t["completeness"].dropna() <= 1.0 + 1e-12).all() and (t["n_unique"] <= t["n_possible"]).all()
    assert t.iloc[:-1]["n_possible"].sum() == allrow.n_possible                       # shells partition the possible set
    assert t["d_high"].iloc[0] > t["d_high"].iloc[-1]
    limited = shell_statistics(df, m50, shells=3, resolution=1.0)
    assert limited.iloc[-1]["d_high"] == pytest.approx(1.0, rel=1e-3) and limited.iloc[-1]["n_reflections"] < len(df)
    with pytest.raises(ValueError):
        shell_statistics(df, m50, shells=0)


# ------------------------------------------------------------------ absolute structure
def _table(n, better, seed=0):
    rng = np.random.default_rng(seed)
    io = rng.uniform(50, 500, n)
    sg = np.full(n, 10.0)
    ic1 = io + np.where(np.arange(n) < better, 1.0, 5.0)      # refinement 1 fits the first `better` reflections better
    ic2 = io + 3.0
    mk = lambda ic: {1: pd.DataFrame({"h": np.arange(n), "k": 0, "l": 0, "Io": io, "Ic": ic, "Isigma": sg})}
    return mk(ic1), mk(ic2)


def test_z_score_formula():
    a, b = _table(100, better=60)
    (r,) = ab.compare(a, b)
    assert (r.n, r.k) == (100, 60) and r.z == pytest.approx(2.0) and r.p == pytest.approx(0.5 + 0.5 * math.erf(2 / math.sqrt(2)))
    (rev,) = ab.compare(b, a)
    assert rev.k == 40 and rev.z == pytest.approx(-2.0) and rev.p == pytest.approx(1 - r.p)
    (w,) = ab.compare(a, b, weighted=True)
    assert w.w is not None and w.n == 100


def test_abs_structure_multiblock_and_errors():
    a, b = _table(50, 30)
    two = {1: a[1].iloc[:25].reset_index(drop=True), 2: a[1].iloc[25:].reset_index(drop=True)}
    two2 = {1: b[1].iloc[:25].reset_index(drop=True), 2: b[1].iloc[25:].reset_index(drop=True)}
    results = ab.compare(two, two2)
    assert [r.block for r in results] == [1, 2, "comb."] and results[2].n == 50
    other = {1: b[1].assign(Io=b[1]["Io"] + 1)}
    with pytest.raises(ValueError, match="not compatible"):
        ab.compare(a, other)



def test_merge_equivalents_survives_zero_intensity_and_sigma(m50):
    df = pd.DataFrame({"h": [1, 1], "k": [2, 2], "l": [3, 3], "Io": [0.0, 0.0], "Ic": [1.0, 2.0],
                       "Isigma": [0.0, 0.0]})
    from dynrocked.ops.merged_stats import merge_equivalents
    out = merge_equivalents(df, reciprocal_matrices(m50))
    assert len(out) == 1 and np.isfinite(out[["Fo", "Fc", "Fsigma", "Fweight"]].to_numpy()).all()


def test_possible_unique_refuses_absurd_limits(m50):
    with pytest.raises(ValueError, match="too high"):
        possible_unique(m50, 60.0)


# ------------------------------------------------------------------ statistics tools on the loaded job
def test_cli_merged_r_and_shell_stats(job, tmp_path, capsys):
    assert main(["jana", "merged-r", str(job) + ".m40", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["unique_p1"] == 5911 and data["Nall_merged"] == 2403 and data["Rall"] == pytest.approx(0.0743, abs=1e-4)
    assert main(["jana", "merged-r", str(job) + ".m83"]) == 0
    assert "MRobs" in capsys.readouterr().out
    csv = tmp_path / "shells.csv"
    assert main(["jana", "shell-stats", str(job) + ".m50", "-n", "4", "-o", str(csv)]) == 0
    assert "compl.%" in capsys.readouterr().out and len(pd.read_csv(csv)) == 5
    (job.parent / "6-Lens.m50").unlink()
    assert main(["jana", "merged-r", str(job) + ".m42"]) == 1
    assert "6-Lens.m50 not found" in capsys.readouterr().err


def _write_inv(job):
    lines = []
    for line in (job.parent / "6-Lens.m83").read_text().splitlines(keepends=True):
        lines.append(line[:14] + f"{float(line[14:27]) * 1.02:13.6E}" + line[27:])
    job.with_name("6-Lens_INV.m83").write_text("".join(lines))


def test_cli_abs_structure(job, capsys):
    assert main(["jana", "abs-structure", str(job) + ".m40"]) == 1                 # no 6-Lens_INV.m83 yet
    assert "6-Lens_INV.m83 not found" in capsys.readouterr().err
    _write_inv(job)
    assert main(["jana", "abs-structure", str(job) + ".m40", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)["results"][0]
    assert res["N"] == 5932 and 0 <= res["k"] <= 5932 and res["Rall1"] != res["Rall2"]
    assert main(["jana", "abs-structure", str(job) + ".m40"]) == 0
    assert "JANA2020 can now calculate" in capsys.readouterr().out
    assert main(["jana", "abs-structure", str(job) + ".m40", "--second", str(job) + ".m83", "--weighted"]) == 0


def test_abs_structure_runs_directly_when_inv_exists(job):
    from dynrocked import Session
    from dynrocked.tools import discover
    spec = discover().get("jana/abs-structure")
    s = Session()
    s.load(str(job) + ".m40")
    assert not spec.direct(s, None)
    _write_inv(job)
    assert spec.direct(s, None) and spec.direct(s, 1)


# ------------------------------------------------------------------ new job from PETS (template = loaded job)
def test_create_job_from_pets(job, tmp_path):
    ds = read_cif_pets(CIF)
    cif = tmp_path / "pets" / "Pos1_dyn.cif_pets"
    cif.parent.mkdir()
    shutil.copy(CIF, cif)
    folder = jobs.new_job_folder(cif, "6-Lens")
    assert folder == cif.parent / "6-Lens"
    files = jobs.create_job_from_pets(ds, job, folder / "6-Lens", cif.name)
    base = folder / "6-Lens"
    assert [f.suffix for f in files] == [".m40", ".m42", ".m50", ".m90", ".m95"] and all(f.exists() for f in files)
    assert files[0].read_bytes() == job.with_suffix(".m40").read_bytes()

    new, old = read_m42(base.with_suffix(".m42")), read_m42(job.with_suffix(".m42"))
    assert new["config"]["nzones"] == [62] and new["frames"]["zone_id"] == list(range(1, 63))
    np.testing.assert_allclose(new["config"]["OM"][0], ds.meta.om, atol=1e-6)
    for col in ("alpha", "beta", "phi", "u", "v", "w"):
        np.testing.assert_allclose(new["frames"][col], ds.frames[col], atol=1e-5, err_msg=col)
    for col in ("scale", "thickness", "in_refinement"):                         # preserved from the template frames
        assert new["frames"][col] == old["frames"][col]
    ormat = old["header"].index("ormat")                                            # settings kept, only the OM may change
    differing = {i for i, (a, b) in enumerate(zip(old["header"], new["header"])) if a != b}
    assert len(new["header"]) == len(old["header"]) and differing <= {ormat + 1, ormat + 2, ormat + 3}
    assert "s.u. block" in base.with_suffix(".m42").read_text()

    m50_old = job.with_suffix(".m50").read_text().splitlines()
    m50_new = base.with_suffix(".m50").read_text().splitlines()
    changed = [(a, b) for a, b in zip(m50_old, m50_new) if a != b]
    assert len(m50_old) == len(m50_new) and [a.split()[0] for a, _ in changed] == ["cell", "esdcell"]
    m50 = read_m50(base.with_suffix(".m50"))
    assert m50.cell == pytest.approx(ds.meta.cell, abs=1e-6) and ds.meta.cell[0] == pytest.approx(5.84168)
    esd = [float(v) for v in changed[1][1].split()[1:]]
    assert esd == pytest.approx(ds.meta.cell_su) and esd[0] == pytest.approx(0.0003)
    m90 = base.with_suffix(".m90").read_text().splitlines()
    assert m90[2].startswith(f"nref {len(ds.reflections)} ") and m90[7] == "end" and m90[8] == "Data Block1"
    first = m90[9]
    r0 = ds.reflections.iloc[0]
    assert tuple(int(first[i:i + 4]) for i in (0, 4, 8)) == (r0.h, r0.k, r0.l)
    assert float(first[12:21]) == pytest.approx(r0.Io, abs=0.06) and len(m90) == 9 + len(ds.reflections)
    assert f"sourcefile {cif.name}" in base.with_suffix(".m95").read_text()

    assert jobs.new_job_folder(cif, "6-Lens") == cif.parent / "6-Lens_2"           # never overwrite a job
    with pytest.raises(FileExistsError):
        jobs.create_job_from_pets(ds, job, base, cif.name)


def test_create_job_keeping_m42_and_m50(job, tmp_path):
    ds = read_cif_pets(CIF)
    base = tmp_path / "keep" / "6-Lens"
    jobs.create_job_from_pets(ds, job, base, "x.cif_pets", update_geometry=False, update_cell=False)
    assert base.with_suffix(".m42").read_text() == job.with_suffix(".m42").read_text()
    assert base.with_suffix(".m50").read_text() == job.with_suffix(".m50").read_text()
    with pytest.raises(FileNotFoundError, match="m40"):
        jobs.create_job_from_pets(ds, tmp_path / "nothing", tmp_path / "X", "x")
    with pytest.raises(ValueError, match="no 'cell' line"):
        jobs.update_m50("title x\n", (1, 1, 1, 90, 90, 90))
    with pytest.raises(ValueError, match="no 'nzones' or 'ormat'"):
        jobs.update_m42(ds, jobs.pets_info(ds), "commands\ncalcdyn 1\nend\n")          # template that is not an m42
    without_su = jobs.update_m50("cell 1 2 3 90 90 90\nesdcell 0 0 0 0 0 0\n", (4, 5, 6, 90, 90, 120))
    assert without_su == "cell 4 5 6 90 90 120\nesdcell 0 0 0 0 0 0\n"                  # no s.u.s given: esdcell kept


def test_cli_from_pets(job, tmp_path, capsys):
    cif = tmp_path / "data" / "Pos1_dyn.cif_pets"
    cif.parent.mkdir()
    shutil.copy(CIF, cif)
    assert main(["jana", "from-pets", str(job) + ".m40", "-c", str(cif), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["job"] == str(cif.parent / "6-Lens" / "6-Lens") and len(data["files"]) == 5
    assert main(["jana", "from-pets", str(job) + ".m40", "-c", str(cif), "--no-geometry", "--no-cell"]) == 0
    assert "m42 copied; m50 copied" in capsys.readouterr().out and (cif.parent / "6-Lens_2" / "6-Lens.m90").exists()
    assert job.with_suffix(".m42").read_text() == (TEST_DATA / "6-Lens.m42").read_text()      # template untouched
    assert main(["jana", "from-pets", str(job) + ".m40", "-c", str(tmp_path / "x.cif_pets")]) == 1
    assert main(["jana", "from-pets", CIF, "-c", str(cif)]) == 1                         # no JANA job loaded


# ------------------------------------------------------------------ thickness batches
def test_assign_thickness_batches():
    alpha = np.linspace(-58, 51, 62)
    t = jobs.assign_thickness_batches(alpha, 6)
    ids = t.batch_id
    assert ids[0] == 1 and ids[-1] == 6 and np.all(np.diff(ids) >= 0) and set(ids) <= set(range(1, 7))
    assert t.table["frames"].sum() == 62 and len(t.table) == 6 and t.table["alpha_low"].is_monotonic_increasing
    assert t.monotonic[0] < t.monotonic[30] < t.monotonic[-1]
    with pytest.raises(ValueError, match="between 1 and"):
        jobs.assign_thickness_batches(alpha, 63)
    with pytest.raises(ValueError, match="same thickness factor"):
        jobs.assign_thickness_batches([10.0, 10.0, 10.0], 2)


def test_cli_thickness_batches_writes_only_with_apply(job, capsys):
    m42 = job.with_suffix(".m42")
    original = m42.read_text()
    assert main(["jana", "thickness-batches", str(job) + ".m40", "-n", "6"]) == 0
    assert "Nothing was written" in capsys.readouterr().out and m42.read_text() == original
    assert main(["jana", "thickness-batches", str(job) + ".m40", "-n", "6", "--apply", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["batches"] == 6
    assert m42.with_name("6-Lens.m42.bak").read_text() == original
    old_lines, new_lines = original.splitlines(), m42.read_text().splitlines()
    changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
    assert len(old_lines) == len(new_lines) and changed and all(old_lines[i][:61] == new_lines[i][:61] for i in changed)
    ids = [int(new_lines[i][61:65]) for i in range(1, len(new_lines)) if new_lines[i - 1].startswith("# Zone")
           and len(new_lines[i]) >= 65 and new_lines[i][60] in "TF"][:62]
    assert ids[0] == 1 and ids[-1] == 6 and ids == sorted(ids)
    assert main(["jana", "thickness-batches", str(job) + ".m40", "-n", "99"]) == 1


def test_thickness_preview():
    from dynrocked import Session
    from dynrocked.tools import discover
    from matplotlib.figure import Figure
    spec = discover().get("jana/thickness-batches")
    s = Session()
    s.load(TEST_DATA / "6-Lens.m40")
    pv = spec.preview(s, spec.params_cls(batches=4))
    fig = Figure()
    pv.draw(fig, "dark")
    assert pv.can_apply and "4 thickness batches" in pv.text and "6-Lens.m42" in pv.confirm
    assert fig.axes[0].get_xlabel() == "Virtual Frame ID"


# ------------------------------------------------------------------ frame check
def test_check_frames_suggestions(jana_ds):
    from dynrocked.ops.frame_check import check_frames, parse_frame_list, report
    c = check_frames([jana_ds], k=2.5)
    assert c.suggested["zone_id"].tolist() == [5, 6, 7] and set(c.suggested["reason"]) == {"Rall outlier"}
    assert c.label == "Virtual Frame ID" and "Suggested for deactivation (3)" in report(c)
    med = np.median(jana_ds.frames["Rall"])
    mad = np.median(np.abs(jana_ds.frames["Rall"] - med)) * 1.4826
    assert c.limits[1] == pytest.approx(med + 2.5 * mad)
    hand = check_frames([jana_ds], k=2.5, also=["1", "1:2"], keep=["6"])
    assert hand.suggested["zone_id"].tolist() == [1, 2, 5, 7]
    zero = jana_ds.copy()
    zero.frames.loc[zero.frames["zone_id"] == 10, "Nobs"] = 0
    zero.frames.loc[zero.frames["zone_id"] == 11, "in_refinement"] = 0
    z = check_frames([zero], k=50)
    assert z.suggested["zone_id"].tolist() == [10] and z.suggested["reason"].iloc[0] == "no observed reflections"
    assert not z.table.set_index("zone_id").loc[11, "active"]
    assert check_frames([jana_ds], metric="wRall", k=50).suggested.empty
    with pytest.raises(ValueError, match="metric"):
        check_frames([jana_ds], metric="R1")
    assert parse_frame_list(["3", "2:7, 9"]) == {(None, 3), (2, 7), (None, 9)}
    with pytest.raises(ValueError, match="block:frame"):
        parse_frame_list(["x"])


def test_set_frame_flags():
    text = (TEST_DATA / "6-Lens.m42").read_text()
    flags = [False] * 62
    flags[4] = flags[61] = True
    new = jobs.set_frame_flags(text, flags)
    parsed = read_m42_text(new)
    assert [i + 1 for i, v in enumerate(parsed["frames"]["in_refinement"]) if not v] == [5, 62]
    assert len(new.splitlines()) == len(text.splitlines())
    with pytest.raises(ValueError, match="more frame lines than the 10 expected"):
        jobs.set_frame_flags(text, flags[:10])
    with pytest.raises(ValueError, match="62 frame lines but 70"):
        jobs.set_frame_flags(text, flags + [False] * 8)


def read_m42_text(text, tmp=None):
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    (d / "x.m42").write_text(text)
    return read_m42(d / "x.m42")


def test_cli_frame_check_apply(job, capsys):
    m42 = job.with_suffix(".m42")
    original = m42.read_text()
    assert main(["jana", "frame-check", str(job) + ".m40", "--k", "2.5"]) == 0
    out = capsys.readouterr().out
    assert "Virtual Frame ID" in out and "Nothing was written" in out and m42.read_text() == original
    assert main(["jana", "frame-check", str(job) + ".m40", "--k", "2.5", "--apply", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["written"] == str(m42) and m42.with_name("6-Lens.m42.bak").read_text() == original
    flags = read_m42(m42)["frames"]["in_refinement"]
    assert [i + 1 for i, v in enumerate(flags) if not v] == [5, 6, 7]
    assert main(["jana", "frame-check", str(job) + ".m40", "--k", "2.5", "--json"]) == 0      # now nothing left
    assert json.loads(capsys.readouterr().out)["suggested"] == []


def test_frame_check_updates_the_session_and_preview(job):
    from dynrocked import Session
    from dynrocked.tools import discover
    from matplotlib.figure import Figure
    spec = discover().get("jana/frame-check")
    s = Session()
    s.load(str(job) + ".m40")
    pv = spec.preview(s, spec.params_cls(k=2.5))
    fig = Figure()
    pv.draw(fig, "light")
    assert pv.can_apply and "Deactivate 3 frames in 6-Lens.m42" in pv.confirm and fig.axes[0].get_xlabel() == "Virtual Frame ID"
    result = spec.run(s, spec.params_cls(k=2.5, apply=True))
    assert result.blocks == [1]
    f = s.datasets[1].frames
    assert f.loc[f["zone_id"].isin([5, 6, 7]), "in_refinement"].eq(0).all() and f["in_refinement"].sum() == 59
    assert not spec.preview(s, spec.params_cls(k=2.5)).can_apply


# ------------------------------------------------------------------ ref-summary
def test_cli_ref_summary(job, tmp_path, capsys, monkeypatch):
    sub = job.parent / "sub"
    sub.mkdir()
    shutil.copy(job.parent / "6-Lens.ref", sub / "Step2.ref")
    (sub / "Broken.ref").write_text("garbage\n")
    assert main(["jana", "ref-summary", str(job.parent)]) == 0
    out = capsys.readouterr().out
    assert "6-Lens" in out and "5932" in out and "Step2" not in out
    assert pd.read_csv(job.parent / "R-factors.csv").loc[0, "wRall"] == 7.48         # written by default
    csv = tmp_path / "r.csv"
    assert main(["jana", "ref-summary", str(job.parent), "--recursive", "-o", str(csv), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert {r["file"] for r in rows} == {"6-Lens", "Step2", "Broken"} and rows[0]["Rall"] == 7.43 and csv.exists()
    monkeypatch.chdir(sub)                                                            # no folder: the current one
    assert main(["jana", "ref-summary", "--no-write-csv"]) == 0
    assert "Step2" in capsys.readouterr().out and not (sub / "R-factors.csv").exists()
    assert main(["jana", "ref-summary", str(tmp_path / "empty_folder_x")]) == 1


def test_ref_summary_defaults_from_the_loaded_job(job):
    from dynrocked import Session
    from dynrocked.tools import discover
    spec = discover().get("jana/ref-summary")
    s = Session()
    assert spec.prefill(s, None) == {}
    s.load(str(job) + ".m40")
    assert spec.prefill(s, None) == {"paths": [job.parent], "output": job.parent / "R-factors.csv"}
    result = spec.run(s, spec.params_cls())                                           # no folder: the job's folder
    assert result.data["output"] == str(job.parent / "R-factors.csv")


# ------------------------------------------------------------------ update-cif
JANA_CIF = """#======================================================================
data_global
_audit_creation_method                 'Jana2020 test'
_publ_section_title ?
loop_
_publ_author_name
?

data_I
_chemical_formula_sum                  'C9 H11 N O3'
_diffrn_radiation_wavelength           0.02508
_diffrn_source                         ?
_diffrn_radiation_source               ?
_diffrn_measurement_device_type        ?
_diffrn_detector                       ?
_diffrn_standards_number               ?
_diffrn_standards_interval_count       ?
_diffrn_source_power                   ?
_diffrn_source_voltage                 ?
_reflns_number_total                   ?
_reflns_number_gt                      ?
_reflns_threshold_expression           ?
_refine_ls_number_parameters           65
_refine_ls_R_factor_gt                 ?
_refine_ls_wR_factor_gt                ?
_refine_ls_R_factor_all                ?
_refine_ls_wR_factor_ref               ?
_refine_ls_goodness_of_fit_ref         ?
_refine_ls_goodness_of_fit_gt          ?
_refine_ls_number_reflns               ?
loop_
_atom_type_symbol
_atom_type_oxidation_number
? ?
_refine_special_details
; ?
;


loop_
 _refln_index_h
 _refln_index_k
 _refln_index_l
   1   2   3
"""


def test_update_cif(job, capsys):
    assert main(["jana", "update-cif", str(job) + ".m40"]) == 1                   # no CIF next to the job
    assert "6-Lens.cif not found. Create it in JANA" in capsys.readouterr().err
    job.with_suffix(".cif").write_text(JANA_CIF)
    assert main(["jana", "update-cif", str(job) + ".m40", "--preset", "eldico-ed1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    out = job.with_name("6-Lens_updated.cif")
    assert data["output"] == str(out) and data["voltage"] == 200000
    text = out.read_text()
    assert text.index("data_global") < text.index("_audit_creation_method") < text.index("data_I")
    assert "_publ_author_name" not in text and "_atom_type_symbol" not in text          # empty loops removed
    assert "_diffrn_standards_interval_count" not in text and "_diffrn_source_power" not in text
    assert "_diffrn_source                         'electron diffractometer'" in text
    assert re.search(r"_diffrn_detector\s+'hybrid-pixel detector, DECTRIS Quadro'", text)
    assert re.search(r"_diffrn_source_voltage\s+200000", text) and "_publ_contact_author_name" not in text
    assert re.search(r"_reflns_number_total\s+5932", text) and re.search(r"_reflns_number_gt\s+4912", text)
    get = lambda tag: float(re.search(rf"{tag}\s+([0-9.]+)", text).group(1))
    assert get("_refine_ls_R_factor_gt") == pytest.approx(0.0690, abs=1e-3) and get("_refine_ls_R_factor_all") == pytest.approx(0.0743, abs=1e-3)
    assert get("_refine_ls_wR_factor_ref") == pytest.approx(0.0748, abs=2e-3)
    assert get("_refine_ls_goodness_of_fit_ref") == pytest.approx(2.55, abs=0.05)             # JANA's GOF(all) in the .ref
    assert get("_refine_ls_goodness_of_fit_gt") == pytest.approx(2.77, abs=0.05)              # JANA's GOF(obs)
    assert "Number of individual data blocks in refinement: 1" in text and "Thickness given in Angstrom." in text
    assert "thickness distribution of a '3'" in text and "adapted based on the goniometer angle" in text
    assert "MRall:" in text and "Number of unique reflections (obs/all): 2216 / 2403" in text
    assert "\n\n\n" not in text and text.rstrip().endswith("3")


def test_update_cif_prefill_and_errors(job, capsys):
    from dynrocked import Session
    from dynrocked.tools import discover
    spec = discover().get("jana/update-cif")
    s = Session()
    s.load(str(job) + ".m40")
    assert spec.prefill(s, None) == {"output": job.with_name("6-Lens_updated.cif")}
    assert {f.name for f in spec.fields} == {"block", "output", "preset"}               # the removed options are gone
    job.with_suffix(".cif").write_text(JANA_CIF)
    (job.parent / "6-Lens.m83").unlink()
    assert main(["jana", "update-cif", str(job) + ".m42"]) == 1
