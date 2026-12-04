"""Chemistry helpers: element table, formula parser, molar mass, density from a unit cell."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from ._data import ELEMENT_TABLE
from .constants import DALTON_TO_KG, NA

Composition = Dict[str, float]

ELEMENTS = {sym: (z, name, mass) for z, sym, name, mass in ELEMENT_TABLE}
ELEMENTS["D"] = (1, "deuterium", 2.0141)
_BY_Z = {z: sym for z, sym, _, _ in ELEMENT_TABLE}
# elements without a standard atomic weight: mass number of the longest-lived isotope (used by `composition`)
LONGEST_LIVED = {"Tc": 98, "Pm": 145, "Po": 209, "At": 210, "Rn": 222, "Fr": 223, "Ra": 226, "Ac": 227, "Np": 237,
                 "Pu": 244, "Am": 243, "Cm": 247, "Bk": 247, "Cf": 251}
_ONE = {s for s in ELEMENTS if len(s) == 1}
_TWO = {s for s in ELEMENTS if len(s) == 2}


def atomic_number(symbol: str) -> int:
    try:
        return ELEMENTS[symbol][0]
    except KeyError:
        raise ValueError(f"unknown element symbol {symbol!r}") from None


def symbol_of(z: int) -> str:
    try:
        return _BY_Z[int(z)]
    except KeyError:
        raise ValueError(f"unknown atomic number {z}") from None


def atomic_mass(symbol: str, isotopes: bool = False) -> float:
    """Standard atomic weight in g/mol. Elements without a standard atomic weight raise ValueError, unless
    `isotopes` is True: then the mass number of the longest-lived isotope is used (Tc 98, Pu 244, ...)."""
    z, name, mass = ELEMENTS[symbol] if symbol in ELEMENTS else (None, None, None)
    if z is None:
        raise ValueError(f"unknown element symbol {symbol!r}")
    if mass is None and isotopes and symbol in LONGEST_LIVED:
        return float(LONGEST_LIVED[symbol])
    if mass is None:
        raise ValueError(f"{name} ({symbol}) has no standard atomic weight in the table")
    return mass


_NUMBER = re.compile(r"\d*\.?\d+")
_ADDUCT = re.compile(r"\s*\+\s*|[·*•]")
_CLOSE = {"(": ")", "[": "]", "{": "}"}


def parse_formula(formula: str) -> Composition:
    """Sum formula -> {symbol: amount}, in the order the elements first appear.

    'H2O', 'Ca(OH)2', 'Ca3[PO4]2', 'Al4.5Si1.5O9.75', 'K Al3 Si3 O12 H2' (blanks are ignored), and adducts
    with a leading multiplier: 'CuSO4·5H2O' (also 'CuSO4*5H2O', 'CuSO4 + 5 H2O'). D is deuterium."""
    if not formula.strip():
        raise ValueError("empty formula")
    total: Composition = {}
    for part in _ADDUCT.split(formula):
        part = re.sub(r"\s+", "", part)
        if not part:
            raise ValueError(f"empty part in the formula {formula!r}")
        factor = 1.0
        lead = re.match(r"(\d*\.?\d+)(?=[A-Z(\[{])", part)
        if lead:
            factor, part = float(lead.group(1)), part[lead.end():]
        for sym, n in _parse_group(part, formula).items():
            total[sym] = total.get(sym, 0.0) + n * factor
    return total


def _parse_group(text: str, formula: str) -> Composition:
    pos = 0

    def number() -> float:
        nonlocal pos
        m = _NUMBER.match(text, pos)
        if not m:
            return 1.0
        pos = m.end()
        return float(m.group())

    def sequence(close):
        nonlocal pos
        comp: Composition = {}
        while pos < len(text):
            ch = text[pos]
            if ch in _CLOSE:
                pos += 1
                inner = sequence(_CLOSE[ch])
                factor = number()
                for sym, n in inner.items():
                    comp[sym] = comp.get(sym, 0.0) + n * factor
            elif ch in ")]}":
                if ch != close:
                    raise ValueError(f"unbalanced bracket {ch!r} in {formula!r}")
                pos += 1
                return comp
            else:
                m = re.match(r"[A-Z][a-z]?", text[pos:])
                if not m:
                    raise ValueError(f"unexpected character {ch!r} in {formula!r}")
                sym = m.group()
                if sym not in ELEMENTS:
                    raise ValueError(f"unknown element {sym!r} in {formula!r}")
                pos += len(sym)
                comp[sym] = comp.get(sym, 0.0) + number()
        if close:
            raise ValueError(f"missing closing bracket {close!r} in {formula!r}")
        return comp

    return sequence(None)


def molar_mass(formula: str | Composition) -> float:
    """Molar mass in g/mol (= mass in Daltons of one formula unit)."""
    comp = parse_formula(formula) if isinstance(formula, str) else formula
    return sum(atomic_mass(sym) * n for sym, n in comp.items())


def mass_kg(formula: str | Composition) -> float:
    return molar_mass(formula) * DALTON_TO_KG


def average_atomic_number(formula: str | Composition) -> float:
    """Mean Z per atom, weighted by the number of atoms (as used for the Kanaya-Okayama range of compounds)."""
    comp = parse_formula(formula) if isinstance(formula, str) else formula
    return sum(atomic_number(s) * n for s, n in comp.items()) / sum(comp.values())


def average_atomic_weight(formula: str | Composition) -> float:
    comp = parse_formula(formula) if isinstance(formula, str) else formula
    return molar_mass(comp) / sum(comp.values())


def density_from_cell(formula: str | Composition, z_units: float, volume_angstrom3: float) -> float:
    """Density in g/cm^3 of a crystal with `z_units` formula units in a cell of the given volume (A^3)."""
    if volume_angstrom3 <= 0 or z_units <= 0:
        raise ValueError("cell volume and number of formula units must be positive")
    return molar_mass(formula) * z_units / (NA * volume_angstrom3 * 1e-24)


def label_to_element(label: str) -> str:
    """Element symbol of an atom label such as 'C12', 'Co1', 'Si2a' ('Q' if there is none)."""
    if label[:2] in _TWO:
        return label[:2]
    if label[:1] in _ONE:
        return label[:1]
    if label[:2].isalpha():
        return label[:2]
    if label[:1].isalpha():
        return label[:1]
    return "Q"


@dataclass(frozen=True)
class CompositionRow:
    symbol: str
    atoms: float                 # per formula unit
    atom_percent: float
    weight_percent: float
    mass: Optional[float]        # in a given total mass (same unit), else None


@dataclass(frozen=True)
class CompositionResult:
    rows: List[CompositionRow]
    atoms: float                 # atoms per formula unit
    molar_mass: float            # g/mol
    unit_mass_g: float           # mass of one formula unit in g
    moles: Optional[float]       # formula units (mol) in the given total mass
    notes: List[str]


MASS_UNITS = {"µg": 1e-6, "mg": 1e-3, "g": 1.0, "kg": 1e3}


def composition(formula: str, total_mass: Optional[float] = None, unit: str = "g") -> CompositionResult:
    """Atom % and weight % of every element; with a total mass also the mass of each element in it and the
    amount of formula units."""
    comp = {s: n for s, n in parse_formula(formula).items() if n > 0}
    if not comp:
        raise ValueError("no elements found")
    if total_mass is not None and not total_mass > 0:
        raise ValueError("the total mass must be positive")
    weights = {s: atomic_mass(s, isotopes=True) for s in comp}
    atoms = sum(comp.values())
    mm = sum(n * weights[s] for s, n in comp.items())
    rows = [CompositionRow(s, n, 100 * n / atoms, 100 * n * weights[s] / mm,
                           None if total_mass is None else total_mass * n * weights[s] / mm) for s, n in comp.items()]
    notes = [f"{s}: mass number of the longest-lived isotope ({weights[s]:g})" for s in comp
             if ELEMENTS[s][2] is None]
    moles = None if total_mass is None else total_mass * MASS_UNITS[unit] / mm
    return CompositionResult(rows, atoms, mm, mm / NA, moles, notes)
