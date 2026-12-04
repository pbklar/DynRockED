"""XPLOR/VESTA tools and the PETS tools (cell, orientations, distortions, smoothing, virtual frames)."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from dynrocked.cli.main import main
from dynrocked.io.m40 import Atom
from dynrocked.io.pts import read_distortions, read_imagelist
from dynrocked.io.vesta import vesta_file
from dynrocked.io.xplor import XplorMap, format_xplor, read_xplor, write_xplor
from dynrocked.ops import distortions as dist
from dynrocked.ops.orientation import cell_table, equal_area_projection, orientation_set, reciprocal_axes
from dynrocked.ops.pts_smooth import smooth_columns
from dynrocked.ops.virtual_frames import real2virtual, virtual2real
from dynrocked.ops.xplor_ops import cut_around_atoms, histogram_sigma, statistics

from conftest import TEST_DATA

PTS = TEST_DATA / "e21-crot-030_dead.pts2"
CIF = TEST_DATA / "e21-crot-030_dead_dyn.cif_pets"


# ------------------------------------------------------------------ XPLOR
def make_map(shape=(5, 6, 7), seed=1):
    nz, ny, nx = shape
    rng = np.random.default_rng(seed)
    return XplorMap("test map", (nx, ny, nz), (0, 0, 0), (nx - 1, ny - 1, nz - 1), (10.0, 11.0, 12.0, 90.0, 90.0, 120.0),
                    rng.normal(0, 0.05, shape))


def test_xplor_roundtrip(tmp_path):
    m = make_map()
    back = read_xplor(write_xplor(m, tmp_path / "m.xplor"))
    assert back.grid == m.grid and back.title == "test map" and back.cell == pytest.approx(m.cell, rel=1e-4)
    np.testing.assert_allclose(back.values, m.values, rtol=2e-5, atol=2e-6)
    assert format_xplor(m).count("\n") == 6 + m.grid[2] + sum(-(-m.grid[0] * m.grid[1] // 6) for _ in range(m.grid[2]))


def test_read_jana_style_xplor_with_touching_numbers(tmp_path):
    text = ("\n    1\nXplorTest\n       2       0       1       2       0       1       2       0       1\n"
            "  0.1000E+02  0.1000E+02  0.1000E+02  0.9000E+02  0.9000E+02  0.9000E+02\nZYX\n"
            "    0\n   0.803232E-01  -0.764264E-01   0.652079E-01  -0.480296E-01\n"
            "    1\n  -0.31067E-01-0.35280E-01-0.35682E-01 0.31156E-01\n")
    f = tmp_path / "j.xplor"
    f.write_text(text)
    m = read_xplor(f)
    assert m.values.shape == (2, 2, 2) and m.values[0, 0, 0] == pytest.approx(0.0803232) and m.values[1, 0, 0] == pytest.approx(-0.031067)
    assert m.values[1, 1, 1] == pytest.approx(0.031156) and m.values[1, 0, 1] == pytest.approx(-0.03528)
    f.write_text(text.replace(" 0.31156E-01", ""))
    with pytest.raises(ValueError, match="expected 8 values"):
        read_xplor(f)
    f.write_text("short\n")
    with pytest.raises(ValueError):
        read_xplor(f)


def test_map_statistics():
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 0.05, 200_000)
    st = statistics(noise)
    assert st.sigma == pytest.approx(0.05, rel=0.01) and st.rmsd == pytest.approx(0.05, rel=0.01)
    assert histogram_sigma(noise) == pytest.approx(0.05, rel=0.15)
    assert st.sigma_used in (st.sigma, st.sigma_fwhm) and st.levels((2, 3)) == (2 * st.sigma_used, 3 * st.sigma_used)
    peaked = np.concatenate([noise, rng.normal(0.5, 0.01, 2000)])                   # a few strong peaks
    assert statistics(peaked).sigma > st.sigma
    flat = statistics(np.zeros(100))                                               # no width at all: falls back to sigma
    assert flat.sigma == 0.0 and flat.sigma_used == 0.0
    with pytest.raises(ValueError):
        statistics(np.array([1.0]))


def test_cut_around_atoms():
    n = 20
    z, y, x = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    source = 1.0 + z * 400 + y * 20 + x
    m = XplorMap("t", (n, n, n), (0, 0, 0), (n - 1,) * 3, (10.0, 10.0, 10.0, 90.0, 90.0, 90.0), source)
    atoms = [Atom("C1", 1.0, (0.5, 0.5, 0.5), (0.02,)), Atom("B1", 1.0, (0.9, 0.9, 0.9), (0.02,))]   # 'B...' is ignored
    res = cut_around_atoms(m, atoms, limit=2.5)
    assert res.map.grid == (11, 11, 11) and res.cell == pytest.approx((5.5, 5.5, 5.5, 90, 90, 90))
    assert res.atoms[0][2:5] == pytest.approx((5 / 11,) * 3)
    v = res.map.values
    assert v[5, 5, 5] == source[10, 10, 10]                                         # centre value copied from the source grid
    assert v[0, 0, 0] == 0.0 and (v == 0).sum() > 0 and (v > 0).sum() > 100
    inside = np.argwhere(v > 0)
    d = np.linalg.norm((inside - 5 * np.array([1, 1, 1])) * 0.5, axis=1)           # 0.5 A per new grid step
    assert d.max() < 2.5 + 1e-9
    with pytest.raises(ValueError, match="no atoms"):
        cut_around_atoms(m, [Atom("B1", 1, (0, 0, 0), (0.1,))])
    boron = cut_around_atoms(m, [Atom("B1", 1.0, (0.5, 0.5, 0.5), (0.02,))], limit=2.5, ignore_prefix="")
    assert boron.map.grid == (11, 11, 11)                                            # real boron kept when asked
    sub = XplorMap("t", (n, n, n), (1, 0, 0), (n - 1,) * 3, m.cell, source)
    with pytest.raises(ValueError, match="whole cell"):
        cut_around_atoms(sub, atoms)


def test_vesta_file():
    text = vesta_file("Title", (5, 6, 7, 90, 90, 90), [("Si1", 1.0, 0.1, 0.2, 0.3, 0.01), ("O2", 0.5, 0.4, 0.5, 0.6),
                      ("C3", 1.0, 0.1, 0.2, 0.3, 0.01, 0.02, 0.03, 0.0, 0.0, 0.0)],
                      xplorlink="map.xplor", isosurface=[0.1, 0.2, 0.3, 0.4, 0.5])
    assert text.startswith("#VESTA_FORMAT_VERSION") and "CELLP\n  5.000000   6.000000   7.000000  90.000000" in text
    assert "IMPORT_DENSITY 1\n+1.000000 map.xplor" in text and "STRUC" in text and "THERI 1" in text and "THERM" in text
    assert " Si " in text and "ISURF" in text and text.count("127 255") == 5
    assert "  0   0 255" in text                                                         # fifth level: blue
    with pytest.raises(ValueError, match="5, 6 or 11"):
        vesta_file(atoms=[("X", 1.0, 0.1)])


def test_cli_xplor_tools(tmp_path, capsys):
    m = make_map((8, 8, 8))
    m.values[4, 4, 4] = 1.0
    shutil.copy(TEST_DATA / "6-Lens.m40", tmp_path / "pot.m40")
    path = write_xplor(m, tmp_path / "pot.xplor")
    assert main(["xplor", "stats", str(path), "--csv", str(tmp_path / "v.csv"), "--plot", str(tmp_path / "h.png"),
                 "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 512 and data["max"] == pytest.approx(1.0, abs=1e-4)
    assert len(pd.read_csv(tmp_path / "v.csv")) == 512 and (tmp_path / "h.png").stat().st_size > 1000
    assert main(["xplor", "stats", str(path)]) == 0
    assert "Factor to get units e/A" in capsys.readouterr().out

    assert main(["xplor", "vesta", str(path), "--sigmas", "2", "4", "-o", str(tmp_path / "pot.vesta")]) == 0
    vesta = (tmp_path / "pot.vesta").read_text()
    assert "IMPORT_DENSITY 1\n+1.000000 pot.xplor" in vesta and vesta.count("127 255") == 2 and "STRUC" in vesta

    big = XplorMap("big", (24, 24, 24), (0,) * 3, (23,) * 3, (20.0, 20.0, 20.0, 90.0, 90.0, 90.0),
                   np.random.default_rng(0).normal(0, 0.05, (24, 24, 24)))
    write_xplor(big, tmp_path / "big.xplor")
    shutil.copy(tmp_path / "pot.m40", tmp_path / "big.m40")
    assert main(["xplor", "cut", str(tmp_path / "big.xplor"), "--limit", "1.5"]) == 0
    assert (tmp_path / "big.CleanAdapt.xplor").exists() and (tmp_path / "big.CleanAdapt.vesta").exists()
    cut = read_xplor(tmp_path / "big.CleanAdapt.xplor")
    assert cut.grid[0] < 24 and (cut.values == 0).any()
    assert main(["xplor", "stats", str(tmp_path / "missing.xplor")]) == 1
    assert main(["xplor", "vesta", str(path), "--m40", str(tmp_path / "none.m40")]) == 1
    (tmp_path / "bad.xplor").write_text("not a map\n" * 10)
    assert main(["xplor", "stats", str(tmp_path / "bad.xplor")]) == 1


# ------------------------------------------------------------------ cell and orientations
def test_cell_table_and_axes(cif_ds):
    t = cell_table([cif_ds])
    assert t.loc[0, ["a", "b", "c"]].tolist() == pytest.approx([5.842, 6.903, 21.139], abs=1e-3)
    assert t.loc[0, "frames"] == 62 and len(t.loc[0, "file_cell"]) == 6
    assert t.loc[0, "file_cell"][:3] == pytest.approx((5.8417, 6.90258, 21.13827), abs=2e-4)
    axes = reciprocal_axes(cif_ds)
    assert np.allclose(np.linalg.norm(axes, axis=1), 1)
    np.testing.assert_allclose(axes[0], cif_ds.meta.om[:, 0] / np.linalg.norm(cif_ds.meta.om[:, 0]))
    mid = reciprocal_axes(cif_ds, "mid")
    assert not np.allclose(mid, axes) and np.allclose(np.linalg.norm(mid, axis=1), 1)
    with pytest.raises(ValueError, match="reference"):
        reciprocal_axes(cif_ds, "nope")


def test_orientation_set_and_projection(cif_ds):
    rot = cif_ds.copy()
    rot.meta.om = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ cif_ds.meta.om             # turned about the beam
    sets = orientation_set([cif_ds, rot])
    assert sets.axes.shape == (2, 3, 3) and sets.names[0] == "e21-crot-030_dead"
    assert sets.axes[0, 2, 2] == pytest.approx(sets.axes[1, 2, 2])                          # c* z component unchanged
    noom = cif_ds.copy()
    noom.meta.om = None
    assert len(orientation_set([cif_ds, noom]).names) == 1
    with pytest.raises(ValueError, match="orientation matrix"):
        orientation_set([noom])
    p = equal_area_projection(np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [0, 0.6, -0.8]]))
    assert p[0] == pytest.approx((0, 0)) and p[1] == pytest.approx((np.sqrt(2), 0)) and p[2] == pytest.approx((0, 0))
    assert p[3, 1] == pytest.approx(-0.6 * np.sqrt(2 / 1.8))                             # (0,-.6,.8): flipped, scale sqrt(2/1.8)
    q = equal_area_projection(np.array([[0, 0.6, -0.8]]), axial=False)
    assert np.hypot(*q[0]) > np.sqrt(2)                                                    # lower hemisphere: outside the circle


def test_orientation_figures(cif_ds):
    from dynrocked.plotting.orientation import orientation_figure
    other = cif_ds.copy()
    other.meta.om = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ cif_ds.meta.om
    sets = orientation_set([cif_ds, other])
    both = orientation_figure(sets)
    assert len(both.axes) == 2 and both.axes[0].name == "3d" and both.axes[1].name == "rectilinear"
    assert len(orientation_figure(sets, view="3d", theme="dark").axes) == 1
    stereo = orientation_figure(sets, view="stereo", axial=False)
    assert len(stereo.axes) == 1 and len(stereo.axes[0].collections) == 3
    many = orientation_set([cif_ds] * 12)
    assert orientation_figure(many) is not None
    with pytest.raises(ValueError, match="view"):
        orientation_figure(sets, view="cube")
    redraw = Figure()
    assert orientation_figure(sets, figure=redraw) is redraw


def test_cli_cell_and_orientations(tmp_path, capsys):
    assert main(["pets", "cell", str(CIF), str(TEST_DATA / "6-Lens.m40"), "--json"]) == 0
    cells = json.loads(capsys.readouterr().out)["cells"]
    assert len(cells) == 2 and cells[0]["a"] == pytest.approx(5.842, abs=1e-3)
    out = tmp_path / "o.png"
    assert main(["pets", "orientations", str(CIF), str(TEST_DATA / "6-Lens.m40"), "-o", str(out), "--view", "stereo",
                 "--reference", "mid", "--theme", "dark", "--no-lines"]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert main(["pets", "orientations", str(CIF), "-o", str(tmp_path / "o3.png"), "--view", "3d"]) == 0


# ------------------------------------------------------------------ distortions
def test_distortion_model_pieces():
    m = dist.DistortionModel(units="percent", calibration=0.01)
    m.rho[0, 0] = 1.0                                                           # 1 % magnification
    x, y = np.array([100.0, 0.0]), np.array([0.0, 50.0])
    _, _, ux, uy = m.distort(x, y)
    np.testing.assert_allclose(ux, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(uy, [0.0, 0.5], atol=1e-12)
    assert m.distort(np.array([0.0]), np.array([0.0]))[2][0] == 0
    px = dist.DistortionModel(units="pixels")
    px.rho[0, 1] = 0.001                                                         # quadratic, pixels
    assert px.distort(np.array([10.0]), np.array([0.0]))[2][0] == pytest.approx(0.1)
    rot = dist.DistortionModel(units="pixels")
    rot.tau[0, 0] = 0.01                                                         # in-plane rotation by 0.01 rad
    _, _, ux, uy = rot.distort(np.array([100.0]), np.array([0.0]))
    assert (ux[0], uy[0]) == pytest.approx((0.0, 1.0), abs=1e-12)
    bad = dist.DistortionModel(units="nm")
    with pytest.raises(ValueError, match="units"):
        bad.displacements(np.array([1.0]), np.array([1.0]))


def test_normalise_signs_and_phases():
    m = dist.DistortionModel()
    m.rho[1] = [-0.2, 0.0, -0.1]
    m.phi_r[1] = 30.0
    m.tau[2] = [0.1, -0.1, 0.0]                                                   # mixed signs stay
    m.phi_r[0] = 77.0
    dist.sanitise_phases(dist.normalise_signs(m))
    assert m.rho[1].tolist() == [0.2, 0.0, 0.1] and m.phi_r[1] == pytest.approx(210.0) and m.phi_r[0] == 0.0
    assert m.tau[2].tolist() == [0.1, -0.1, 0.0] and any("mixes" in n for n in m.notes) and any("negative" in n for n in m.notes)
    x, y = np.array([30.0, -40.0]), np.array([20.0, 60.0])
    a = dist.DistortionModel(units="pixels")
    a.rho[1] = [-0.01, 0, 0]
    a.phi_r[1] = 30.0
    before = a.displacements(x, y)
    after = dist.normalise_signs(a).displacements(x, y)
    np.testing.assert_allclose(before[0], after[0], atol=1e-12)                    # the model is unchanged by the rewrite


def test_read_distortions_from_pts2():
    block = read_distortions(PTS)
    assert block.units == "percent" and block.calibration == pytest.approx(0.006875) and len(block.values) == 34
    m = dist.model_from_block(block)
    assert m.centre == pytest.approx((1.219, -18.7666)) and m.diff_shift == (0.0, 0.0)
    assert m.rho[0, 2] == pytest.approx(0.215948) and m.rho[2, 0] == pytest.approx(0.06) and m.phi_r[2] == pytest.approx(55.0)
    assert m.tau[0, 2] == pytest.approx(0.444281) and m.tau[2, 0] == pytest.approx(0.06) and m.phi_t[1] == pytest.approx(270.0)
    assert m.phi_t[2] == pytest.approx(10.0) and "centre" in m.summary()


def test_read_distortions_errors(tmp_path):
    f = tmp_path / "x.pts2"
    f.write_text("lambda 0.025\n")
    with pytest.raises(ValueError, match="no 'distortions' block"):
        read_distortions(f)
    f.write_text("distortions\n 1 2 3\nenddistortions\n")
    with pytest.raises(ValueError, match="expected 34"):
        read_distortions(f)
    f.write_text("distortunits furlongs\ndistortions\n" + " 0\n" * 34 + "enddistortions\n")
    with pytest.raises(ValueError, match="percent"):
        read_distortions(f)
    f.write_text("distortions\n" + " 0\n" * 34 + "enddistortions\n")                   # no calibration: demo value + note
    assert dist.model_from_block(read_distortions(f)).notes


def test_shapes_and_sample_model():
    for shape in dist.SHAPES:
        curves, as_points = dist.shape_geometry(shape, 400)
        assert curves and as_points == (shape == "dense grid")
        assert all(np.max(np.hypot(*c)) <= 400 * np.sqrt(2) + 1e-9 for c in curves)
    with pytest.raises(ValueError):
        dist.shape_geometry("hexagon", 1)
    s = dist.sample_model()
    assert s.phi_t[1] == 270.0 and s.rho[0, 2] == 0.2022


def test_distortion_figure_and_explorer():
    from dynrocked.plotting.distortion import DistortionExplorer, distortion_figure
    model = dist.model_from_block(read_distortions(PTS))
    fig = distortion_figure(model, shape="squares", theme="dark", title="t")
    assert len(fig.axes) == 2 and len(fig.axes[1].collections) >= 1
    fp, fc = Figure(figsize=(12, 6)), Figure(figsize=(14, 8))
    ex = DistortionExplorer(fp, fc, model, "rings", 5.0, 300.0)
    assert len(ex.S) == 6 + 2 * 12 and len(fp.axes) == 2
    v = ex.values()
    assert v["exag"] == 5.0 and v["rmax"] == 300.0 and v["rad_0_3"] == pytest.approx(0.215948, abs=1e-3)   # slider step 0.001
    ex.S["tan_2_1"].set_val(0.3)                                                    # ties: radial follows, phase offset -45
    assert ex.S["rad_2_1"].val == pytest.approx(0.3)
    ex.S["rad_phi_2"].set_val(100.0)                                                # tangential phase = radial phase - 45
    assert ex.S["tan_phi_2"].val == pytest.approx(55.0)
    ex.S["rad_1_2"].set_val(0.9)
    assert ex.S["tan_1_2"].val == pytest.approx(0.3, abs=2e-3)                       # one third
    assert ex.model().rho[1, 1] == pytest.approx(0.9) and ex.model().units == "percent"
    ex.reset()
    assert ex.S["exag"].val == 1.0 and ex.S["rad_0_3"].val == 0.0 and ex.S["rmax"].val == 300.0


def test_cli_distortions(tmp_path, capsys):
    out = tmp_path / "d.png"
    assert main(["pets", "distortions", str(PTS), "-o", str(out), "--shape", "dense grid"]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG" and "distortion centre" in capsys.readouterr().out
    assert main(["pets", "distortions", "--demo", "-o", str(tmp_path / "demo.png"), "--theme", "dark"]) == 0
    assert main(["pets", "distortions"]) == 1                                         # neither file nor demo
    assert main(["pets", "distortions", str(PTS)]) == 1                                # no output requested
    assert main(["pets", "distortions", str(tmp_path / "none.pts2"), "-o", str(out)]) == 1
    assert main(["pets", "distortions", str(PTS), "--demo", "-o", str(out)]) == 1


# ------------------------------------------------------------------ smoothing
def test_imagelist_roundtrip_and_smoothing():
    il = read_imagelist(PTS)
    assert il.table.shape == (380, 18) and il.table.loc[0, "imgname"] == "dp-crot/001.tif"
    assert il.to_text() == PTS.read_text(encoding="utf-8")                                 # unchanged -> identical
    res = smooth_columns(il, ["xcenter", "ycenter"], 2)
    x = np.arange(380)
    expected = np.polyval(np.polyfit(x, il.table["xcenter"].to_numpy(float), 2), x)
    np.testing.assert_allclose(res.fitted["xcenter"], expected)
    np.testing.assert_allclose(res.image_list.table["xcenter"], expected)
    assert res.rms_change["xcenter"] == pytest.approx(np.sqrt(np.mean((il.table["xcenter"] - expected) ** 2)))
    new_lines = res.image_list.to_text().splitlines()
    old_lines = PTS.read_text(encoding="utf-8").splitlines()
    changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
    assert len(changed) >= 370 and len(new_lines) == len(old_lines)
    first_old, first_new = old_lines[changed[0]].split(), new_lines[changed[0]].split()
    cols = list(il.table.columns)
    diff = [c for c, a, b in zip(cols, first_old, first_new) if a != b]
    assert set(diff) <= {"xcenter", "ycenter"}                                              # other columns untouched
    assert len(first_old[cols.index("xcenter")].split(".")[1]) == len(first_new[cols.index("xcenter")].split(".")[1])
    with pytest.raises(ValueError, match="not in the image list"):
        smooth_columns(il, ["nothing"])
    with pytest.raises(ValueError, match="imgname"):
        smooth_columns(il, ["imgname"])
    with pytest.raises(ValueError, match="order"):
        smooth_columns(il, ["xcenter"], 400)


def test_cli_smooth_centers(tmp_path, capsys):
    shutil.copy(PTS, tmp_path / "p.pts2")
    out, plot = tmp_path / "ps.pts2", tmp_path / "s.png"
    assert main(["pets", "smooth-centers", str(tmp_path / "p.pts2"), "-n", "1", "-c", "xcenter", "ycenter", "alpha",
                 "-o", str(out), "--plot", str(plot), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data["rms_change"]) == {"xcenter", "ycenter", "alpha"} and plot.stat().st_size > 1000
    table = read_imagelist(out).table
    assert np.allclose(np.diff(table["xcenter"], 2), 0, atol=2e-3)                          # linear up to the rounding
    assert main(["pets", "smooth-centers", str(tmp_path / "p.pts2")]) == 0
    assert (tmp_path / "p_smooth.pts2").exists()
    assert main(["pets", "smooth-centers", str(tmp_path / "p.pts2"), "-c", "nope"]) == 1
    assert main(["pets", "smooth-centers", str(tmp_path / "none.pts2")]) == 1


# ------------------------------------------------------------------ virtual frames
def test_virtual_and_real_frames():
    assert virtual2real(1, 10, 5) == (1, 10) and virtual2real(3, 10, 5) == (11, 20)
    assert virtual2real(3, 10, -5) == (11, 20)                                       # negative step = 5 overlapping frames
    assert real2virtual(12, 10, 5) == [2, 3] and real2virtual(1, 10, 5) == [1] and real2virtual(100, 10, 10) == [10]
    for frame in range(1, 60):                                                       # consistency with virtual2real
        for v in real2virtual(frame, 7, 3):
            lo, hi = virtual2real(v, 7, 3)
            assert lo <= frame <= hi
        covered = [v for v in range(1, 30) if virtual2real(v, 7, 3)[0] <= frame <= virtual2real(v, 7, 3)[1]]
        assert real2virtual(frame, 7, 3) == covered
    for bad in ((0, 10, 5), (1, 0, 5), (1, 10, -10)):
        with pytest.raises(ValueError):
            virtual2real(*bad)
    with pytest.raises(ValueError):
        real2virtual(0, 10, 5)


def test_cli_virtual_frames(capsys):
    assert main(["pets", "virtual-frames", "-m", "10", "-s", "5", "--virtual", "3", "--real", "12", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["virtual"] == {"first": 11, "last": 20} and data["real"] == [2, 3]
    assert main(["pets", "virtual-frames", "-m", "10", "-s", "5"]) == 1
    assert main(["pets", "virtual-frames", "-m", "10", "-s", "-10", "--real", "3"]) == 1
