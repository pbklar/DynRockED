import numpy as np
import pytest

from dynrocked.core import diffraction as dif
from dynrocked.core.lattice import unit_cell_parameters
from dynrocked.core.stats import intensity_to_f, r_factors, safe_ratio


def test_rotations_are_orthonormal():
    r = dif.goniometer_rotation([10.0, -30.0], [0.5, 2.0], [20.0, 0.0], [0.1, 0.0])
    for m in r:
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(m) == pytest.approx(1.0)


def test_rotation_matches_dynrock_convention():
    # DynRock: alpha about x gives ((1,0,0),(0,ca,-sa),(0,sa,ca))
    a = np.radians(30)
    np.testing.assert_allclose(dif.rot_x(30), [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    np.testing.assert_allclose(dif.rot_y(30), [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_excitation_error_on_ewald_sphere_is_zero():
    k = dif.wavevector(0.025)
    kz = k[2]
    gz = -kz - np.sqrt(kz ** 2 - 0.25)         # |K+g| = |K| for g = (0.5, 0, gz)
    g = np.array([0.5, 0.0, gz])
    assert dif.excitation_error(k, g) == pytest.approx(0.0, abs=1e-12)


def test_rsg_continuous_and_precession():
    k = dif.wavevector(0.025)
    xyz = np.array([[0.3, 0.4, 0.0]])
    sg = dif.excitation_error(k, xyz)
    phi = 1.0
    semi = np.radians(phi)
    assert dif.rsg(sg, xyz, phi, "continuous")[0] == pytest.approx(abs(sg[0]) / (0.4 * semi))
    assert dif.rsg(sg, xyz, phi, "precession")[0] == pytest.approx(abs(sg[0]) / (0.5 * semi))
    assert np.isnan(dif.rsg(sg, xyz, 0, "continuous")[0])
    with pytest.raises(ValueError):
        dif.rsg(sg, xyz, phi, "static")


def test_azimuth_quadrants():
    xyz = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float)
    np.testing.assert_allclose(dif.azimuth(xyz), [45, 135, -45, -135])


def test_unit_cell_orthorhombic():
    om = np.diag([1 / 5.0, 1 / 6.0, 1 / 20.0])
    cell = unit_cell_parameters(om)
    assert (cell["a"], cell["b"], cell["c"]) == pytest.approx((5.0, 6.0, 20.0))
    assert (cell["alpha"], cell["beta"], cell["gamma"]) == pytest.approx((90.0, 90.0, 90.0))
    assert cell["V"] == pytest.approx(600.0)


def test_unit_cell_matches_pets_header(cif_ds):
    cell = unit_cell_parameters(cif_ds.meta.om)       # header of the test file: 5.84168 6.90258 21.13839
    assert cell["a"] == pytest.approx(5.84168, rel=2e-3)
    assert cell["b"] == pytest.approx(6.90258, rel=2e-3)
    assert cell["c"] == pytest.approx(21.13839, rel=2e-3)


def test_intensity_to_f_negative_and_zero():
    fo, fs = intensity_to_f([4.0, -1.0, 0.0], [2.0, 2.0, 2.0])
    np.testing.assert_allclose(fo, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(fs, [0.5, 1.0, 1.0])


def test_r_factors_perfect_and_empty():
    r = r_factors([1, 2, 3], [1, 2, 3], [0.1, 0.1, 0.1])
    assert r.Rall == 0 and r.Robs == 0 and r.wRall == 0
    assert np.isnan(r_factors([1], [1, 2], [1]).Rall)
    assert np.isnan(safe_ratio(1.0, 0.0))
