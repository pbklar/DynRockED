"""Reflection geometry (x, y, z, g, Sg, d2x, azimuth, RSg, DSg) from OM, wavelength and frame angles."""
import logging

import numpy as np

from ..core import diffraction as dif
from ..core.datasets import Dataset

log = logging.getLogger("dynrocked")

GEOMETRY_COLUMNS = ("x", "y", "z", "g", "Sg", "d2x", "azimuth", "RSg", "DSg")


def set_geometry(ds: Dataset, geometry: str) -> Dataset:
    """Return a copy with geometry 'continuous' or 'precession' (call update_geometry afterwards)."""
    if geometry not in ("continuous", "precession"):
        raise ValueError("geometry must be 'continuous' or 'precession'")
    out = ds.copy()
    out.meta.geometry = geometry
    return out


def update_geometry(ds: Dataset) -> Dataset:
    out = ds.copy()
    r, fr, meta = out.reflections, out.frames, out.meta
    if r is None or fr is None or "zone_id" not in r:
        log.warning("%s: geometry needs frames and reflections with zone_id", ds.label())
        return out
    if meta.wavelength is None or meta.om is None:
        log.warning("%s: wavelength or orientation matrix missing, geometry not updated", ds.label())
        return out
    geometry = meta.geometry or "precession"
    log.info("Update reflection geometry of %s. Mode: %s", ds.label(), geometry)

    per_frame = fr.set_index("zone_id").reindex(r["zone_id"].to_numpy())
    missing = per_frame["alpha"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} reflections refer to zone ids not in the frame table")
    zero = np.zeros(len(r))
    ed_phi = per_frame["EDphi"].fillna(0).to_numpy() if "EDphi" in per_frame else zero
    ed_theta = per_frame["EDtheta"].fillna(0).to_numpy() if "EDtheta" in per_frame else zero

    xyz = dif.xyz_from_hkl(meta.om, r[["h", "k", "l"]].to_numpy())
    rotation = dif.goniometer_rotation(per_frame["alpha"].to_numpy(), per_frame["beta"].to_numpy(),
                                       ed_phi, ed_theta)
    rotated = dif.rotate(xyz, rotation)
    k = dif.wavevector(meta.wavelength)
    sg = dif.excitation_error(k, rotated)
    phi = per_frame["phi"].to_numpy()

    r["x"], r["y"], r["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]      # unrotated, as in DynRock
    r["g"] = np.linalg.norm(xyz, axis=1)
    r["Sg"] = sg
    r["d2x"] = dif.distance_to_x_axis(rotated)
    r["azimuth"] = dif.azimuth(rotated)
    r["RSg"] = dif.rsg(sg, rotated, phi, geometry)
    r["DSg"] = dif.rc_half_width_limit(sg, rotated, phi, geometry)
    return out
