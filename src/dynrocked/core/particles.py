"""Particle kinematics, Bragg's law and detector calibration (the calculators of the author's web page).

Energies in keV, lengths in Angstrom. Constants CODATA 2018. Particles: electron, neutron, proton, alpha particle,
singly charged Ar and Ga ions (FIB; mean atomic mass of the natural isotope mixture minus one electron mass) and
photons (rest energy 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

HC = 12.398419843320026         # h c in keV Angstrom
C = 299792458.0                 # m/s
AMU = 931494.10242              # atomic mass unit in keV/c^2
ME = 510.99895                  # electron rest energy in keV


@dataclass(frozen=True)
class Particle:
    label: str
    rest_energy: float          # keV
    default: tuple              # (value, energy unit) shown when the particle is chosen


PARTICLES = {
    "electron": Particle("Electron", ME, (200.0, "keV")),
    "neutron": Particle("Neutron", 939565.42052, (25.3, "meV")),
    "proton": Particle("Proton", 938272.08816, (1.0, "MeV")),
    "alpha": Particle("Alpha particle", 3727379.4066, (5.0, "MeV")),
    "ar": Particle("Argon ion Ar+ (FIB)", 39.948 * AMU - ME, (30.0, "keV")),
    "ga": Particle("Gallium ion Ga+ (FIB)", 69.723 * AMU - ME, (30.0, "keV")),
    "photon": Particle("Photon", 0.0, (10.0, "keV")),
}
ENERGY_UNITS = {"meV": 1e-6, "eV": 1e-3, "keV": 1.0, "MeV": 1e3, "GeV": 1e6}      # -> keV
LENGTH_UNITS = {"pm": 0.01, "Å": 1.0, "nm": 10.0}                                 # -> Angstrom
GIVEN = ("energy", "wavelength", "beta", "speed")


@dataclass(frozen=True)
class State:
    """Kinematics of a particle with kinetic energy T (keV) and rest energy M (keV)."""
    T: float
    M: float

    @property
    def pc(self) -> float:
        return math.sqrt(self.T * (self.T + 2 * self.M))

    @property
    def wavelength(self) -> float:                          # Angstrom
        return HC / self.pc

    @property
    def gamma(self) -> float:
        return (self.T + self.M) / self.M if self.M else math.inf

    @property
    def beta(self) -> float:
        return self.pc / (self.T + self.M) if self.M else 1.0

    @property
    def wavelength_classic(self) -> float:                  # non-relativistic formula
        return HC / math.sqrt(2 * self.M * self.T) if self.M else math.nan

    @property
    def beta_classic(self) -> float:
        return math.sqrt(2 * self.T / self.M) if self.M else math.nan

    @property
    def interaction_constant(self) -> float:
        """sigma = (2 pi / (lambda U)) (m0c^2 + eU) / (2 m0c^2 + eU) in rad / (V nm) (electrons: eU = T)."""
        lam_nm, volt = self.wavelength / 10, self.T * 1000
        return 2 * math.pi / (lam_nm * volt) * (self.M + self.T) / (2 * self.M + self.T)


def particle(name: str) -> Particle:
    try:
        return PARTICLES[name]
    except KeyError:
        raise ValueError(f"unknown particle {name!r}; one of {', '.join(PARTICLES)}") from None


def kinetic_energy(name: str, given: str, value: float, unit: Optional[str] = None) -> float:
    """Kinetic energy in keV from one given quantity: energy (unit meV..GeV), wavelength (pm, Å, nm),
    beta = v/c, or speed in m/s. Raises ValueError with a message for the user."""
    m = particle(name).rest_energy
    if not (value > 0 and math.isfinite(value)):
        raise ValueError("Please enter a positive number.")
    if given == "energy":
        return value * ENERGY_UNITS[unit or "keV"]
    if given == "wavelength":
        pc = HC / (value * LENGTH_UNITS[unit or "Å"])
        return pc * pc / (math.sqrt(pc * pc + m * m) + m)
    if given in ("beta", "speed"):
        if m == 0:
            raise ValueError("Photons always move at the speed of light: give the energy or the wavelength.")
        b = value if given == "beta" else value / C
        if b >= 1:
            raise ValueError("β = v/c must be smaller than 1." if given == "beta" else
                             "The speed must be smaller than the speed of light (2.998 × 10⁸ m/s).")
        s = math.sqrt(1 - b * b)
        return m * b * b / (s * (1 + s))                  # (gamma - 1) M, numerically stable
    raise ValueError(f"given quantity must be one of {', '.join(GIVEN)}")


def value_of(given: str, unit: Optional[str], state: State) -> float:
    """The value of the given quantity for a state (to keep the state when the quantity or unit changes)."""
    if given == "energy":
        return state.T / ENERGY_UNITS[unit or "keV"]
    if given == "wavelength":
        return state.wavelength / LENGTH_UNITS[unit or "Å"]
    if given == "beta":
        return state.beta
    return state.beta * C


def best_energy(kev: float) -> tuple:
    """(value, unit) with the value between 1 and 1000 where possible."""
    unit = "meV" if kev < 1e-3 else "eV" if kev < 1 else "keV" if kev < 1e3 else "MeV" if kev < 1e6 else "GeV"
    return kev / ENERGY_UNITS[unit], unit


# ------------------------------------------------------------------------------------------ Bragg
BRAGG_GIVEN = {"theta": "θ (°)", "twotheta": "2θ (°)", "twothetamrad": "2θ (mrad)", "d": "d (Å)",
               "dstar": "d* = 1/d (1/Å)"}


def bragg_theta(wavelength: float, given: str, value: float) -> float:
    """Bragg angle theta in radians (first order) from theta, 2theta, d or d*."""
    if not (wavelength > 0 and value > 0):
        raise ValueError("Please enter positive values for λ and for the given quantity.")
    if given == "theta":
        theta = math.radians(value)
    elif given == "twotheta":
        theta = math.radians(value) / 2
    elif given == "twothetamrad":
        theta = value / 2000
    elif given in ("d", "dstar"):
        d = value if given == "d" else 1 / value
        s = wavelength / (2 * d)
        if s > 1:
            raise ValueError("No diffraction: λ > 2d.")
        theta = math.asin(s)
    else:
        raise ValueError(f"given quantity must be one of {', '.join(BRAGG_GIVEN)}")
    if not 0 < theta < math.pi / 2:
        raise ValueError("θ must lie between 0° and 90°.")
    return theta


# ------------------------------------------------------------------------------------------ detector
def sampling_per_pixel(pixel_um: float, camera_length_mm: float, wavelength: float) -> float:
    """Reciprocal-space sampling in 1/A per pixel (PETS2 'aperpixel'; small-angle approximation p / (lambda L))."""
    if not (pixel_um > 0 and camera_length_mm > 0 and wavelength > 0):
        raise ValueError("Please enter positive values for pixel size, camera length and λ.")
    return pixel_um * 1e-3 / (wavelength * camera_length_mm)


def at_distance(pixels: float, pixel_um: float, camera_length_mm: float, wavelength: float) -> tuple:
    """(2theta in rad, exact d* in 1/A) at a distance in pixels from the direct beam."""
    two_theta = math.atan(pixels * pixel_um * 1e-3 / camera_length_mm)
    return two_theta, 2 * math.sin(two_theta / 2) / wavelength


# ------------------------------------------------------------------------------------------ cameras (PETS2 aperpixel)
# Nominal physical pixel sizes in micrometre. The images may be stored binned: multiply by the binning.
CAMERAS = {                       # key: (label, pixel size in um)
    "cheetah": ("ASI Cheetah (Timepix/Medipix3)", 55.0),
    "merlin": ("Quantum Detectors MerlinEM", 55.0),
    "quadro": ("Dectris QUADRO / SINGLA", 75.0),
    "arina": ("Dectris ARINA", 100.0),
    "hypix": ("Rigaku HyPix-ED", 100.0),
    "oneview": ("Gatan OneView", 15.0),
    "rio": ("Gatan Rio", 9.0),
    "k3": ("Gatan K3", 5.0),
    "orius": ("Gatan Orius SC200/SC600/SC1000", 7.4),
    "us1000": ("Gatan UltraScan 1000", 14.0),
    "us4000": ("Gatan UltraScan 4000", 15.0),
    "ceta": ("Thermo Fisher Ceta / Falcon", 14.0),
    "f416": ("TVIPS TemCam-F416", 15.6),
    "de16": ("Direct Electron DE-16", 6.5),
}


def electron_wavelength(kilovolt: float) -> float:
    """Relativistic electron wavelength in Angstrom for an acceleration voltage in kV."""
    if not kilovolt > 0:
        raise ValueError("The acceleration voltage must be positive.")
    return State(kilovolt, ME).wavelength


def camera_length_for(aperpixel: float, pixel_um: float, wavelength: float) -> float:
    """Effective camera length in mm that gives `aperpixel` (inverse of sampling_per_pixel)."""
    if not (aperpixel > 0 and pixel_um > 0 and wavelength > 0):
        raise ValueError("Aperpixel, pixel size and λ must be positive.")
    return pixel_um * 1e-3 / (wavelength * aperpixel)
