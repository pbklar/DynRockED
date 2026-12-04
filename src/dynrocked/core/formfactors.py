"""Electron scattering factors (Peng 5-Gaussian parameterisation, ITC Vol. C Table 4.3.2.2, s <= 2 1/A),
X-ray form factors (ITC Vol. C Table 6.1.1.4, Z = 1-98) and the Mott-Bethe conversion.

s = sin(theta)/lambda = |g|/2 in 1/A; the factors are returned in Angstrom. `u` is the mean square
displacement (U = B/(8 pi^2)) in A^2.

Other parameter sets (e.g. Peng's high-angle table up to s = 6) can be loaded from a JSON file that maps an
element symbol to [[a1..a5], [b1..b5]] with `load_parameter_file`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

import re

from ._data import PENG_ITC4322
from ._xray import XRAY_ITC6114
from .chemistry import atomic_number, symbol_of

ParameterSet = Dict[str, Tuple[np.ndarray, np.ndarray]]

MOTT_BETHE = 0.0239934          # A / (e) ... f_el = 0.0239934 (Z - f_x) / s^2


def _builtin() -> ParameterSet:
    return {sym: (np.array(a), np.array(b)) for sym, (_, a, b) in PENG_ITC4322.items()}


PENG2 = _builtin()


def load_parameter_file(path) -> ParameterSet:
    """JSON {symbol: [[a1..a5], [b1..b5]]} -> parameter set usable with `scattering_factor`."""
    data = json.loads(Path(path).read_text())
    return {sym: (np.asarray(ab[0], dtype=float), np.asarray(ab[1], dtype=float)) for sym, ab in data.items()}


def _symbol(element: Union[str, int]) -> str:
    return symbol_of(element) if isinstance(element, (int, np.integer)) else element


def scattering_factor(element: Union[str, int], s, u: float = 0.0, parameters: ParameterSet = PENG2):
    """Electron scattering factor f(s) in Angstrom of a neutral atom (symbol or atomic number)."""
    symbol = _symbol(element)
    if symbol not in parameters:
        raise ValueError(f"no scattering-factor parameters for {symbol!r}")
    a, b = parameters[symbol]
    s2 = np.asarray(s, dtype=float) ** 2
    f = sum(ai * np.exp(-bi * s2) for ai, bi in zip(a, b))
    return f * np.exp(-8 * np.pi ** 2 * u * s2) if u else f


def mott_bethe(z: int, xray_f, s):
    """Electron scattering factor (A) from an X-ray form factor (electrons) at s > 0."""
    s2 = np.asarray(s, dtype=float) ** 2
    return MOTT_BETHE * (z - np.asarray(xray_f, dtype=float)) / s2


def available_elements(parameters: ParameterSet = PENG2):
    return sorted(parameters, key=atomic_number)


def xray_factor(element: Union[str, int], s):
    """X-ray form factor f(s) in electrons of a neutral atom (ITC Vol. C Table 6.1.1.4, no anomalous dispersion)."""
    symbol = _symbol(element)
    if symbol not in XRAY_ITC6114:
        raise ValueError(f"no X-ray form-factor parameters for {symbol!r}")
    p = XRAY_ITC6114[symbol]
    s2 = np.asarray(s, dtype=float) ** 2
    return p[8] + sum(p[2 * i] * np.exp(-p[2 * i + 1] * s2) for i in range(4))


Z_MAX = 98                      # both parameterisations cover Z = 1-98


def _z_of(token: str) -> int:
    token = token.strip()
    if token.isdigit():
        z = int(token)
        if not 1 <= z <= Z_MAX:
            raise ValueError(f"atomic number {token} is outside 1-{Z_MAX}")
        return z
    symbol = token[:1].upper() + token[1:].lower()
    if symbol == "D":
        raise ValueError("deuterium: use H for form factors")
    try:
        z = atomic_number(symbol)
    except ValueError:
        raise ValueError(f"unknown element {token!r}") from None
    if z > Z_MAX:
        raise ValueError(f"{symbol} (Z = {z}) is outside 1-{Z_MAX}")
    return z


def parse_element_list(text: str) -> list:
    """'Si, Al, O', '1-42' (H to Mo), 'Fe 8-10' or 'H-Mo' -> atomic numbers (in the given order, no repeats)."""
    tokens = [t for t in re.split(r"[\s,;]+", text) if t]
    if not tokens:
        raise ValueError("please enter at least one element")
    out = []
    for token in tokens:
        parts = re.split(r"[-–]", token)
        if len(parts) == 2 and all(parts):
            a, b = _z_of(parts[0]), _z_of(parts[1])
            step = 1 if a <= b else -1
            zs = range(a, b + step, step)
        elif len(parts) == 1:
            zs = [_z_of(token)]
        else:
            raise ValueError(f"cannot read {token!r}")
        out += [z for z in zs if z not in out]
    return out
