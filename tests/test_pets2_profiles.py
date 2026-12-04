"""PETS2 jobs (*.pts2) as blocks, reflection profiles written by PETS (*.rprofall / *.rprofstr) and the tools
offered for them."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from dynrocked import Session
from dynrocked.io import pts, rprof
from dynrocked.io.registry import detect_format
from dynrocked.ops.plotdata import column_label
from dynrocked.ops.status import describe
from dynrocked.tools import discover

from conftest import TEST_DATA

PTS = TEST_DATA / "e21-crot-030_dead.pts2"
PROFILES = Path(__file__).parent / "data" / "example.rprofstr"


@pytest.fixture
def pets_tree(tmp_path):
    """Two PETS2 jobs in subfolders; the first one with its cif_pets and profile files."""
    a, b = tmp_path / "a", tmp_path / "x" / "b"
    a.mkdir(); b.mkdir(parents=True)
    shutil.copy(PTS, a / "job.pts2")
    shutil.copy(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets", a / "job_dyn.cif_pets")
    shutil.copy(PROFILES, a / "job.rprofstr")
    shutil.copy(PROFILES, a / "job_2.rprofall")
    shutil.copy(PTS, b / "other.pts2")
    (b / "notes.txt").write_text("not a job")
    return tmp_path


# ------------------------------------------------------------------ reflection profiles
def test_read_rprof_blocks_and_columns():
    df = rprof.read_rprof(PROFILES)
    assert list(df.columns) == list(rprof.FILE_COLUMNS) + ["profile"]
    assert len(df) == 29 and sorted(df["profile"].unique()) == [1, 2, 3, 4]
    assert df.groupby("profile").size().tolist() == [7, 7, 8, 7]
    first = df.iloc[0]
    assert (first.h, first.k, first.l, first.zone_id) == (-7, -14, 9, 301)
    assert first.Io == pytest.approx(894.817688) and first.Ic == pytest.approx(248.595123)
    assert first.azimuth == pytest.approx(np.degrees(-2.746))                    # radians in the file, degrees here


def test_load_rprof_as_profile_block(pets_tree):
    ds, = rprof.load_rprof(PROFILES)
    assert ds.kind == "Reflection profiles" and ds.has_profiles and ds.meta.source_format == "rprof"
    assert ds.meta.info["profiles"] == 4 and ds.meta.info["strong_only"]
    assert len(ds.frames) == ds.reflections["zone_id"].nunique() and ds.meta.wavelength is None
    full, = rprof.load_rprof(pets_tree / "a" / "job_2.rprofall")                  # the job next to it gives lambda
    assert not full.meta.info["strong_only"] and full.meta.wavelength == pytest.approx(0.0251)
    assert rprof.pts_for(pets_tree / "a" / "job_2.rprofall") == pets_tree / "a" / "job.pts2"
    assert rprof.pts_for(PROFILES) is None
    assert detect_format(PROFILES) == "rprof" and detect_format(PTS) == "pets2"
    assert column_label("zone_id", fmt="rprof") == "Frame" and column_label("zone_id", fmt="pets2") == "Image"
    with pytest.raises(ValueError):
        bad = pets_tree / "bad.rprofstr"
        bad.write_text("#     1\n  1 2 three\n")
        rprof.read_rprof(bad)


# ------------------------------------------------------------------ PETS2 jobs
def test_pts_settings_and_related_files(pets_tree):
    s = pts.read_settings(PTS)
    assert s["lambda"] == pytest.approx(0.0251) and s["aperpixel"] == pytest.approx(0.006875)
    assert s["geometry"] == "continuous" and s["virtualframes"] == (9, 6, -1, 1)
    files = pts.related_files(pets_tree / "a" / "job.pts2")
    assert [f.name for f in files["cif_pets"]] == ["job_dyn.cif_pets"]
    assert [f.name for f in files["rprofstr"]] == ["job.rprofstr"] and [f.name for f in files["rprofall"]] == ["job_2.rprofall"]
    assert [p.name for p in pts.find_pts_files(pets_tree)] == ["job.pts2", "other.pts2"]       # subfolders too
    with pytest.raises(FileNotFoundError):
        pts.find_pts_files(pets_tree / "missing")


def test_pts2_job_is_a_block(pets_tree):
    s = Session()
    bid, = s.load(PTS)
    ds = s.datasets[bid]
    assert ds.kind == "PETS2 job" and ds.reflections is None and not ds.has_profiles
    assert len(ds.frames) == 380 and ds.frames["zone_id"].tolist()[:3] == [1, 2, 3]
    assert ds.meta.wavelength == pytest.approx(0.0251) and ds.meta.geometry == "continuous"
    text = describe(ds)
    assert "(PETS2 job)" in text and "9 images merged, step 6" in text and "380 images" in text
    assert "e21-crot-030_dead_dyn.cif_pets" in text


def test_pets_tools_are_offered_for_pets2_blocks(pets_tree, tmp_path):
    reg = discover()
    s = Session()
    bid, = s.load(pets_tree / "a" / "job.pts2")
    pets2 = {spec.qualname for spec in reg.all() if "pets2" in spec.formats}
    assert pets2 == {"pets/aperpixel", "pets/distortions", "pets/smooth-centers", "pets/virtual-frames"}
    assert all(spec.formats == ("jana",) for spec in reg.all() if spec.qualname.startswith("jana/"))
    assert reg.get("pets/virtual-frames").prefill(s, bid) == {"merge": 9, "step": 6}
    assert reg.get("pets/distortions").prefill(s, bid)["pts"] == pets_tree / "a" / "job.pts2"
    spec = reg.get("pets/smooth-centers")
    out = spec.prefill(s, bid)["output"]
    assert out.name == "job_smooth.pts2"
    result = spec.run(s, spec.params_cls(block=bid, output=out, order=1))
    assert out.exists() and "xcenter" in result.text


def test_old_image_list_without_header():
    """Older PETS2 files have no 'imagelistheader'; the columns are fixed (see the '#columns:' comment)."""
    ala = TEST_DATA / "L-alanine" / "L-alanine_3DED.pts2"
    il = pts.read_imagelist(ala)
    assert list(il.table.columns) == list(pts.OLD_IMAGELIST_COLUMNS) and len(il.table) == 160
    first = il.table.iloc[0]
    assert first.alpha == -39.6518 and first.intscale == 0.9972 and first.useforcalc == 1 and first.alphaorig == -39.75
    assert il.to_text() == ala.read_text(encoding="utf-8")                        # unchanged values: same file
    ds, = pts.load_pts(ala)
    assert len(ds.frames) == 160 and "intscale" in ds.frames


def test_frame_plots_skip_images_not_used_for_calculations(tmp_path):
    from dynrocked.ops.plotdata import frame_series
    path = tmp_path / "job.pts2"
    il = pts.read_imagelist(PTS)
    il.table.loc[[0, 1, 5], "useforcalc"] = 0
    path.write_text(il.to_text(), encoding="utf-8")
    ds, = pts.load_pts(path)
    s = frame_series(ds, "zone_id", "intscale")
    assert s.n == 377 and s.hidden == 3 and 1 not in s.x and 6 not in s.x and 3 in s.x
    assert "3 with useforcalc 0 not plotted" in s.description()
    assert frame_series(ds, "zone_id", "useforcalc").n == 380                     # the flag itself: all images
    from dynrocked.ops.plotdata import frame_columns
    cols = frame_columns(ds)
    assert cols.index("dalpha") == cols.index("alpha") + 1 and cols.index("dbeta") == cols.index("beta") + 1
    d = frame_series(ds, "zone_id", "dalpha")
    used = ds.frames[ds.frames["useforcalc"] != 0]
    assert d.n == 377 and np.allclose(d.y, used["alpha"] - used["alphaorig"])
    assert np.allclose(frame_series(ds, "zone_id", "dbeta").y, used["beta"] - used["betaorig"])
    assert "dalpha" not in ds.frames                                              # the block is not changed
    old, = pts.load_pts(TEST_DATA / "L-alanine" / "L-alanine_3DED.pts2")            # old layout has them too
    assert frame_series(old, "zone_id", "dalpha").y[0] == pytest.approx(-39.6518 + 39.75)
    other = ds.copy()
    other.meta.source_format = "jana"
    assert "dalpha" not in frame_columns(other)
    assert frame_series(other, "zone_id", "intscale").hidden == 0


def test_physics_tools_are_command_line_only():
    reg = discover()
    physics = [spec for spec in reg.all() if spec.qualname.startswith("physics/")]
    assert {s.name for s in physics} >= {"particle", "bragg", "detector", "composition", "formfactor", "contrast"}
    assert not any(s.gui for s in physics)
