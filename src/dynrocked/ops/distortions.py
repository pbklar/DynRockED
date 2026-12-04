"""PETS2 optical distortion model (Brazda, Klementova, Krysiak & Palatinus, IUCrJ 9, 735-755 (2022), eqs. 1-7).

    x' = x + (dr cos(phi) - dt sin(phi))      y' = y + (dr sin(phi) + dt cos(phi))
    dr = sum_n cos[n(phi - phi_rn)] * sum_m rho_nm r^m      dt = sum_n cos[n(phi - phi_tn)] * sum_m tau_nm r^m
    m = 1..3 (linear, quadratic, cubic), n = 0..2 (periodicity); r and phi are measured from the distortion centre.

Units: PETS2 'percent' -> dr_px = c/100 * cal^(m-1) * r_px^m  (cal in 1/Angstrom per pixel); 'pixels' -> c * r_px^m.
Port of PTS_distortions.py (the model and file reading; the figures are in dynrocked.plotting.distortion).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np

from ..io.pts import DistortionBlock

log = logging.getLogger("dynrocked")

POWERS = (1, 2, 3)               # linear, quadratic, cubic
HARMONICS = (0, 1, 2)            # n = 0, 1, 2
DEMO_CALIBRATION = 0.003693      # 1/Angstrom per pixel (example value from the paper, DS1)
SHAPES = ("rings", "squares", "dense grid")
MDESC = {1: "linear", 2: "quadratic", 3: "cubic"}
# Names from the first column of Table 1 of Brazda et al. (2022)
TABLE1 = {("rad", 0, 1): "Magnification", ("tan", 0, 1): "In-plane rotation", ("rad", 0, 3): "Barrel-pincushion",
          ("tan", 0, 3): "Spiral", ("rad", 2, 1): "Elliptical", ("tan", 2, 1): "Elliptical",
          ("rad", 1, 2): "Parabolic", ("tan", 1, 2): "Parabolic"}
# Tie relations from Table 1: tangential = scale * radial (amplitude), tangential phase = radial phase + offset (deg)
TIES = (dict(rad_amp="rad_2_1", tan_amp="tan_2_1", amp_scale=1.0, rad_phase="rad_phi_2", tan_phase="tan_phi_2",
             phase_offset=-45.0),                                                       # elliptical
        dict(rad_amp="rad_1_2", tan_amp="tan_1_2", amp_scale=1.0 / 3.0, rad_phase="rad_phi_1", tan_phase="tan_phi_1",
             phase_offset=-90.0))                                                       # parabolic


@dataclass
class DistortionModel:
    centre: tuple = (0.0, 0.0)               # distortion centre, pixels
    diff_shift: tuple = (0.0, 0.0)           # primary beam minus distortion centre, pixels
    units: str = "percent"                   # "percent" or "pixels"
    calibration: float = DEMO_CALIBRATION    # 1/Angstrom per pixel (percent units only)
    rho: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))        # radial     [n, m-1]
    phi_r: np.ndarray = field(default_factory=lambda: np.zeros(3))           # degrees
    tau: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))        # tangential [n, m-1]
    phi_t: np.ndarray = field(default_factory=lambda: np.zeros(3))           # degrees
    sg_terms: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))   # kept, not applied
    notes: List[str] = field(default_factory=list)

    def _to_pixels(self, coeff):
        if self.units == "percent":
            scale = np.array([self.calibration ** (m - 1) for m in POWERS]) / 100.0
        elif self.units == "pixels":
            scale = np.ones(len(POWERS))
        else:
            raise ValueError(f"unknown distortion units: {self.units!r}")
        return coeff * scale

    def displacements(self, x, y):
        """Radial and tangential displacement (pixels) at points (x, y) measured from the distortion centre."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        r, phi = np.hypot(x, y), np.arctan2(y, x)
        rho_px, tau_px = self._to_pixels(self.rho), self._to_pixels(self.tau)
        dr = np.zeros_like(r)
        dt = np.zeros_like(r)
        for n in HARMONICS:
            radial = sum(rho_px[n, i] * r ** m for i, m in enumerate(POWERS))
            tangential = sum(tau_px[n, i] * r ** m for i, m in enumerate(POWERS))
            dr += np.cos(n * (phi - np.radians(self.phi_r[n]))) * radial
            dt += np.cos(n * (phi - np.radians(self.phi_t[n]))) * tangential
        return dr, dt

    def distort(self, x, y, exaggeration: float = 1.0):
        """Distorted (x', y') and the unexaggerated displacement (ux, uy); x, y relative to the distortion centre."""
        dr, dt = self.displacements(x, y)
        phi = np.arctan2(y, x)
        ux = dr * np.cos(phi) - dt * np.sin(phi)
        uy = dr * np.sin(phi) + dt * np.cos(phi)
        return x + exaggeration * ux, y + exaggeration * uy, ux, uy

    def summary(self) -> str:
        lines = [f"units: {self.units}   calibration: {self.calibration} 1/A per px",
                 f"distortion centre: {self.centre} px   primary-beam offset from centre: {self.diff_shift} px",
                 "radial     n: [linear, quadratic, cubic] (%)   phase (deg)"]
        lines += [f"  n={n}: " + ", ".join(f"{c:9.4f}" for c in self.rho[n]) + f"   {self.phi_r[n]:9.4f}" for n in HARMONICS]
        lines.append("tangential n: [linear, quadratic, cubic] (%)   phase (deg)")
        lines += [f"  n={n}: " + ", ".join(f"{c:9.4f}" for c in self.tau[n]) + f"   {self.phi_t[n]:9.4f}" for n in HARMONICS]
        return "\n".join(lines)


def normalise_signs(model: DistortionModel) -> DistortionModel:
    """Rewrite harmonics n = 1, 2 that have only negative amplitudes as positive ones with a shifted phase
    (cos(n(phi - phi0)) with a minus sign equals cos(n(phi - phi0 - 180/n))). Mixed signs stay as they are."""
    for coeff, phase, name in ((model.rho, model.phi_r, "radial"), (model.tau, model.phi_t, "tangential")):
        for n in (1, 2):
            if np.any(coeff[n] < 0):
                if np.all(coeff[n] <= 0):
                    coeff[n] *= -1.0
                    phase[n] = (phase[n] + 180.0 / n) % 360.0
                    model.notes.append(f"{name} n={n} had only negative amplitudes; rewritten as positive "
                                       f"with phase shifted by {180.0 / n:g} deg")
                else:
                    model.notes.append(f"{name} n={n} mixes positive and negative amplitudes; these cannot be "
                                       "expressed with one phase")
    return model


def sanitise_phases(model: DistortionModel) -> DistortionModel:
    """Phases are kept in [0, 360). The phase of n = 0 has no effect, so it is set to 0."""
    for phase in (model.phi_r, model.phi_t):
        phase[:] = np.mod(phase, 360.0)
        phase[0] = 0.0
    return model


def model_from_block(block: DistortionBlock, calibration: float | None = None) -> DistortionModel:
    """DistortionModel from the 34 numbers of a PETS2 'distortions' block."""
    v = block.values
    centre, diff = v[0:2], v[2:4]
    radial, tangential, sg = v[4:16].reshape(3, 4), v[16:28].reshape(3, 4), v[28:34].reshape(2, 3)
    cal = block.calibration if block.calibration is not None else (calibration or DEMO_CALIBRATION)
    model = DistortionModel(centre=(float(centre[0]), float(centre[1])), diff_shift=(float(diff[0]), float(diff[1])),
                            units=block.units, calibration=cal, rho=radial[:, :3].copy(), phi_r=radial[:, 3].copy(),
                            tau=tangential[:, :3].copy(), phi_t=tangential[:, 3].copy(), sg_terms=sg.copy())
    if block.calibration is None and block.units == "percent":
        model.notes.append(f"no calibration in file, using {cal} 1/A per pixel")
    if np.any(sg != 0):
        model.notes.append("Sg (precession) terms are read but not drawn")
    return sanitise_phases(normalise_signs(model))


def sample_model() -> DistortionModel:
    """Example values (used by the teaching mode)."""
    m = DistortionModel(units="percent", calibration=DEMO_CALIBRATION)
    m.rho[0, 2], m.phi_r[2], m.rho[2, 0] = 0.2022, 70.3441, 0.1396
    m.tau[0, 2], m.phi_t[1], m.tau[2, 0], m.phi_t[2] = 0.3344, 270.0, 0.1396, 25.3441
    return sanitise_phases(m)


def shape_geometry(shape: str, rmax: float):
    """Ideal point set for a shape relative to the pattern centre: (list of (x, y) arrays, as_points flag)."""
    if shape == "rings":
        theta = np.linspace(0, 2 * np.pi, 361)
        return [(r * np.cos(theta), r * np.sin(theta)) for r in np.linspace(rmax / 8, rmax, 8)], False
    if shape == "squares":
        corners = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], dtype=float)
        t = np.linspace(0, 4, 480, endpoint=False)
        side = np.floor(t).astype(int)
        frac = (t - side)[:, None]
        base = corners[side] * (1 - frac) + corners[(side + 1) % 4] * frac
        base = np.vstack([base, base[:1]])
        return [((base * s)[:, 0], (base * s)[:, 1]) for s in np.linspace(rmax / 8, rmax, 8)], False
    if shape == "dense grid":
        g = np.linspace(-rmax, rmax, 41)
        X, Y = np.meshgrid(g, g)
        inside = X ** 2 + Y ** 2 <= rmax ** 2
        return [(X[inside], Y[inside])], True
    raise ValueError(f"unknown shape {shape!r}")


def model_from_values(values: dict, source: DistortionModel) -> DistortionModel:
    """Model from slider values (keys cx cy px py rad_n_m tan_n_m rad_phi_n tan_phi_n); units and calibration
    come from `source`."""
    cx, cy = values["cx"], values["cy"]
    m = DistortionModel(centre=(cx, cy), diff_shift=(values["px"] - cx, values["py"] - cy), units=source.units,
                        calibration=source.calibration)
    for n in HARMONICS:
        m.phi_r[n], m.phi_t[n] = values[f"rad_phi_{n}"], values[f"tan_phi_{n}"]
        for i, mm in enumerate(POWERS):
            m.rho[n, i], m.tau[n, i] = values[f"rad_{n}_{mm}"], values[f"tan_{n}_{mm}"]
    m.sg_terms = source.sg_terms.copy()
    return m
