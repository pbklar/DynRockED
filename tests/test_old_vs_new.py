"""Characterisation tests: the new code must reproduce what the old DynRock computed."""
import numpy as np
import pytest

REL = 1e-6


def _num(values):
    return np.array([np.nan if v == "NaN" else v for v in values], dtype=float)


def check_head(series, expected, rel=REL, abs_=1e-9):
    np.testing.assert_allclose(series.to_numpy(dtype=float)[:len(expected)], _num(expected), rtol=rel, atol=abs_)


def check_sum(series, expected, rel=REL):
    v = series.to_numpy(dtype=float)
    assert np.nansum(v) == pytest.approx(expected, rel=rel, abs=1e-9)


# ------------------------------------------------------------------ JANA job
def test_jana_frames(jana_ds, baseline):
    ref = baseline["jana_blocks"]["1"]["zones"]
    f = jana_ds.frames
    assert len(f) == ref["n"] == 62
    assert jana_ds.meta.geometry == ref["Geometry"]
    assert jana_ds.meta.wavelength == pytest.approx(ref["Wavelength"])
    np.testing.assert_allclose(jana_ds.meta.om, ref["OM"])
    for col, key in (("zone_id", "ZoneID"), ("alpha", "Alpha"), ("beta", "Beta"), ("phi", "Phi"),
                     ("scale", "scale"), ("thickness", "thickness"), ("EDphi", "EDphi"), ("EDtheta", "EDtheta")):
        check_head(f[col], ref[key])
    check_sum(f["alpha"], ref["Alpha_sum"])


def test_jana_reflections(jana_ds, baseline):
    ref = baseline["jana_blocks"]["1"]["refl"]
    r = jana_ds.reflections
    assert len(r) == ref["n"] == 5932
    assert [tuple(t) for t in r[["h", "k", "l"]].head(5).to_numpy()] == [tuple(t) for t in ref["HKL"]]
    for col, key in (("zone_id", "ZoneID"), ("Io", "Io"), ("Ic", "Ic"), ("Isigma", "Isigma"), ("Fo", "Fo"),
                     ("Fc", "Fc"), ("Fsigma", "Fsigma"), ("wDF", "wDF"), ("Io_over_sigma", "Io_over_sigma")):
        check_head(r[col], ref[key])
    for col in ("Fo", "Fc", "Fsigma", "Io", "wDF"):
        check_sum(r[col], ref[col + "_sum"])


def test_jana_r_factors(jana_ds, baseline):
    ref = baseline["jana_blocks"]["1"]["refl"]
    s = jana_ds.meta.stats
    assert s["Nobs"] == ref["Nobs"] and s["Nall"] == ref["Nall"]
    for k in ("Robs", "Rall", "wRall"):
        assert s[k] == pytest.approx(ref[k], rel=1e-9)


def test_jana_geometry_matches_old(jana_ds, baseline):
    """Sg, RSg, DSg, g, d2x, azimuth against the pure-python implementation."""
    ref = baseline["jana_blocks"]["1"]["refl"]
    r = jana_ds.reflections
    for col in ("g", "d2x", "azimuth", "Sg", "RSg", "DSg"):
        assert len(r[col]) == ref[col + "_len"]
        check_head(r[col], ref[col], rel=1e-6, abs_=1e-8)
        check_sum(r[col], ref[col + "_sum"], rel=1e-5)


# ------------------------------------------------------------------ cif_pets
def test_cif_pets_zones_and_reflections(cif_ds, baseline):
    ref = baseline["cif_pets"]
    z, r = ref["zones"], ref["refl"]
    assert len(cif_ds.frames) == z["n"] and len(cif_ds.reflections) == r["n"]
    assert cif_ds.meta.geometry == z["Geometry"]
    assert cif_ds.meta.wavelength == pytest.approx(z["Wavelength"])
    np.testing.assert_allclose(cif_ds.meta.om, z["OM"])
    assert cif_ds.meta.details == ref["details"]
    for col, key in (("alpha", "Alpha"), ("beta", "Beta"), ("omega", "Omega"), ("phi", "Phi"), ("scale", "scale")):
        check_head(cif_ds.frames[col], z[key])
    for col, key in (("Io", "Io"), ("Isigma", "Isigma"), ("Fo", "Fo"), ("Fsigma", "Fsigma"),
                     ("Io_over_sigma", "Io_over_sigma")):
        check_head(cif_ds.reflections[col], r[key])
    for col in ("Fo", "Fsigma", "Sg", "RSg", "g", "d2x", "azimuth"):
        check_sum(cif_ds.reflections[col], r[col + "_sum"], rel=1e-5)
    assert cif_ds.meta.stats["Nobs"] == r["Nobs"]
