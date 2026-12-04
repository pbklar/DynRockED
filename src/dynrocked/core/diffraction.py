"""Diffraction geometry, vectorised with numpy (successor of dynrockmath.py).

Coordinate system: z || electron beam, x || alpha tilt axis, y || beta tilt axis.
All reciprocal-space quantities are in 1/Angstrom, angles in degrees unless noted.
"""
import numpy as np

AXIS_EPS = 1e-6          # below this distance to the tilt axis RSg is set to a huge value
RSG_AT_AXIS = 9999999.0


def wavevector(wavelength: float) -> np.ndarray:
    return np.array([0.0, 0.0, -1.0 / wavelength])


def _rot(angle_deg, kind):
    a = np.radians(np.asarray(angle_deg, dtype=float))
    c, s = np.cos(a), np.sin(a)
    one, zero = np.ones_like(a), np.zeros_like(a)
    if kind == "x":
        rows = ((one, zero, zero), (zero, c, -s), (zero, s, c))
    elif kind == "y":
        rows = ((c, zero, s), (zero, one, zero), (-s, zero, c))
    else:
        rows = ((c, -s, zero), (s, c, zero), (zero, zero, one))
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))     # shape (..., 3, 3)


def rot_x(angle_deg):
    """Rotation about x (alpha). Accepts scalars or arrays."""
    return _rot(angle_deg, "x")


def rot_y(angle_deg):
    """Rotation about y (beta)."""
    return _rot(angle_deg, "y")


def rot_z(angle_deg):
    """Rotation about z (omega / EDphi)."""
    return _rot(angle_deg, "z")


def xyz_from_hkl(om, hkl) -> np.ndarray:
    """xyz = OM . hkl for one hkl (3,) or many (n, 3)."""
    return np.asarray(hkl, dtype=float) @ np.asarray(om, dtype=float).T


def goniometer_rotation(alpha, beta, ed_phi=0.0, ed_theta=0.0) -> np.ndarray:
    """[(Rphi.Rtheta).R(-phi)] . (Ralpha.Rbeta); arrays of equal length allowed."""
    gonio = rot_x(alpha) @ rot_y(beta)
    correction = rot_z(ed_phi) @ rot_y(ed_theta) @ rot_z(-np.asarray(ed_phi, dtype=float))
    return correction @ gonio


def rotate(xyz, rotation) -> np.ndarray:
    """Apply (n,3,3) or (3,3) rotation(s) to (n,3) points."""
    xyz = np.asarray(xyz, dtype=float)
    if np.ndim(rotation) == 2:
        return xyz @ np.asarray(rotation).T
    return np.einsum("nij,nj->ni", rotation, xyz)


def excitation_error(k, xyz) -> np.ndarray:
    """Sg = (|K|^2 - |K+g|^2) / (2|K|); Palatinus et al. (2015) Acta Cryst A71, 235, eq. (7)."""
    k = np.asarray(k, dtype=float)
    kg = k + np.asarray(xyz, dtype=float)
    kk = float(k @ k)
    return (kk - np.sum(kg * kg, axis=-1)) / (2.0 * np.sqrt(kk))


def distance_to_x_axis(xyz) -> np.ndarray:
    """Distance to the projected tilt axis (sqrt(y^2 + z^2))."""
    xyz = np.asarray(xyz, dtype=float)
    return np.hypot(xyz[..., 1], xyz[..., 2])


def azimuth(xyz) -> np.ndarray:
    """Azimuth in degrees (-180 .. 180), independent of z."""
    xyz = np.asarray(xyz, dtype=float)
    sgn = np.where(xyz[..., 1] < 0, -1.0, 1.0)
    return np.degrees(np.arctan2(sgn * distance_to_x_axis(xyz), xyz[..., 0]))


def _lever(xyz, geometry):
    if geometry == "precession":
        return np.linalg.norm(xyz, axis=-1)
    if geometry == "continuous":
        return distance_to_x_axis(xyz)
    raise ValueError(f"unknown geometry {geometry!r} (use 'precession' or 'continuous')")


def rsg(sg, xyz, phi, geometry="continuous", absolute=True) -> np.ndarray:
    """RSg <= 1: reflection passes through the exact Bragg condition during the frame.
    NaN where phi == 0."""
    phi = np.asarray(phi, dtype=float)
    semi = np.radians(phi)
    lever = _lever(np.asarray(xyz, dtype=float), geometry)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(sg, dtype=float) / (lever * semi)
    if geometry == "continuous":
        out = np.where(lever < AXIS_EPS, RSG_AT_AXIS, out)
    out = np.where(phi == 0, np.nan, out)
    return np.abs(out) if absolute else out


def rc_half_width_limit(sg, xyz, phi, geometry="continuous") -> np.ndarray:
    """DSg: largest rocking-curve half width that is still fully rocked on the frame."""
    phi = np.asarray(phi, dtype=float)
    out = _lever(np.asarray(xyz, dtype=float), geometry) * np.radians(phi) - np.abs(sg)
    return np.where(phi == 0, np.nan, out)
