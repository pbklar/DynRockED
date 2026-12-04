"""Electron physics: wavelength, velocity, mass, interaction constant, interaction range (Kanaya-Okayama)
and detector calibration. All functions accept numpy arrays. Voltages are acceleration voltages in volt unless
the name says kV."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import C, H, M0, MN, Q


def wavelength(voltage):
    """Relativistic de Broglie wavelength in metre: lambda = h / sqrt(2 m0 q U + (qU/c)^2)."""
    u = np.asarray(voltage, dtype=float)
    return H * (2 * M0 * Q * u + (Q * u / C) ** 2) ** -0.5


def wavelength_classic(voltage):
    """Non-relativistic wavelength in metre (only for comparison)."""
    return H / (2 * M0 * Q * np.asarray(voltage, dtype=float)) ** 0.5


def voltage_from_wavelength(wavelength_m):
    """Acceleration voltage in volt for a given wavelength in metre (inverse of `wavelength`)."""
    lam = np.asarray(wavelength_m, dtype=float)
    return (C * (M0 * M0 * C * C + H * H / lam ** 2) ** 0.5 - M0 * C * C) / Q


def mass(voltage):
    """Relativistic mass in kg."""
    return (M0 * C * C + Q * np.asarray(voltage, dtype=float)) / C ** 2


def momentum(voltage):
    u = np.asarray(voltage, dtype=float)
    return (2 * M0 * Q * u + (Q * u / C) ** 2) ** 0.5


def velocity(voltage):
    """Relativistic velocity in m/s."""
    u = np.asarray(voltage, dtype=float)
    return C * (1 - (M0 * M0 * C ** 4) / (M0 * C * C + Q * u) ** 2) ** 0.5


def velocity_classic(voltage):
    return (2 * Q * np.asarray(voltage, dtype=float) / M0) ** 0.5


def beta(voltage):
    return velocity(voltage) / C


def gamma(voltage):
    return 1 / (1 - beta(voltage) ** 2) ** 0.5


def interaction_constant(voltage):
    """Interaction parameter sigma = 2 pi m lambda / h^2 in rad/(kV A) (Kirkland, eq. 5.6)."""
    unit_factor = 1e10 / (1000 * Q)
    return 2 * np.pi * mass(voltage) * wavelength(voltage) / H ** 2 / unit_factor


def kanaya_okayama(voltage, atomic_number, atomic_weight, density, relativistic: bool = True):
    """Electron range (interaction volume depth/diameter) in metre after Kanaya & Okayama (1972), eq. 10
    (relativistic) or eq. 9. Empirical formula: units are those of the paper (voltage in V, atomic weight
    in g/mol, density in g/cm^3); valid for about 10 - 1000 kV. For compounds use the average Z and A."""
    u = np.asarray(voltage, dtype=float)
    if relativistic:
        corrector = (1 + 0.978e-6 * u) ** (5 / 3) / (1 + 1.957e-6 * u) ** (4 / 3)
        return 2.76e-11 * u ** (5 / 3) * atomic_weight / (atomic_number ** (8 / 9) * density) * corrector / 100
    return 5.025e-12 / 0.182 * u ** (5 / 3) * atomic_weight / (atomic_number ** (8 / 9) * density) / 100


def dstar_per_pixel(wavelength_angstrom: float, pixel_size_mm: float, camera_length_mm: float) -> float:
    """Reciprocal-space calibration in 1/A per detector pixel (small angles)."""
    return pixel_size_mm / (wavelength_angstrom * camera_length_mm)


def ewald_radius(wavelength_angstrom):
    """Radius of the Ewald sphere 1/lambda in 1/A."""
    return 1.0 / np.asarray(wavelength_angstrom, dtype=float)


def neutron_wavelength(velocity_ms):
    return H / (MN * np.asarray(velocity_ms, dtype=float))


@dataclass(frozen=True)
class ElectronProperties:
    voltage_kv: float
    wavelength_pm: float
    wavelength_classic_pm: float
    velocity_c: float
    mass_ratio: float                # m / m0 (= gamma)
    interaction_constant: float      # rad / (kV A)


def electron_properties(voltage_kv: float) -> ElectronProperties:
    u = voltage_kv * 1000.0
    return ElectronProperties(
        voltage_kv=voltage_kv, wavelength_pm=float(wavelength(u)) * 1e12,
        wavelength_classic_pm=float(wavelength_classic(u)) * 1e12, velocity_c=float(beta(u)),
        mass_ratio=float(mass(u) / M0), interaction_constant=float(interaction_constant(u)))
