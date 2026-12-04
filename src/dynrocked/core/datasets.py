"""Data model: a Dataset bundles the frame (zone) table and the reflection table of one block.

Replaces DynRock's parallel lists (ZoneBlock / ReflectionBlock) and the `Mother` back-reference.
Both tables are pandas DataFrames; operations return new Datasets instead of mutating.

Frame table columns (all optional except zone_id, alpha, beta, phi):
    zone_id alpha beta omega phi u v w scale thickness in_refinement EDphi EDtheta
    + per-frame statistics filled by ops.rfactors: Robs Rall wRall Nobs Nall
Reflection table columns:
    h k l zone_id Io Isigma Ic Fo Fc Fsigma Fweight wDF DeltaI DeltaF
    Io_over_sigma DI_over_sigma Fo_over_sigma DF_over_sigma obs_flag M80Factor
    + geometry (ops.geometry): x y z g Sg d2x azimuth RSg DSg
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class BlockMeta:
    origin: Optional[Path] = None                 # file the data came from
    block_id: Optional[int] = None                # id inside the Session
    source_block_id: Optional[int] = None         # block id inside the source file (e.g. JANA)
    source_format: Optional[str] = None           # 'jana', 'cif_pets', 'pets2', 'rprof', 'rocking'
    wavelength: Optional[float] = None            # Angstrom
    geometry: Optional[str] = None                # 'continuous' | 'precession'
    om: Optional[np.ndarray] = None               # 3x3 orientation matrix
    cell: Optional[tuple] = None                  # a b c alpha beta gamma as written in the source file
    cell_su: Optional[tuple] = None               # their standard uncertainties (if the file gives them)
    details: Optional[str] = None                 # free text (cif_pets measurement details)
    stats: dict = field(default_factory=dict)     # block R factors: Nobs Nall Robs Rall wRall
    info: dict = field(default_factory=dict)      # format-specific extras (PETS2 settings, rocking-curve job ...)

    def copy(self) -> "BlockMeta":
        return replace(self, om=None if self.om is None else self.om.copy(), stats=dict(self.stats),
                       info=dict(self.info))


@dataclass
class Dataset:
    meta: BlockMeta = field(default_factory=BlockMeta)
    frames: Optional[pd.DataFrame] = None
    reflections: Optional[pd.DataFrame] = None

    @property
    def block_id(self):
        return self.meta.block_id

    def copy(self) -> "Dataset":
        return Dataset(self.meta.copy(),
                       None if self.frames is None else self.frames.copy(),
                       None if self.reflections is None else self.reflections.copy())

    @property
    def kind(self) -> str:
        """What the block is, as shown in the session tree."""
        return KINDS.get(self.meta.source_format, "Data")

    @property
    def has_profiles(self) -> bool:
        """Reflection profiles (one reflection measured or calculated at several orientations): PETS2 .rprof*
        files and the rocking curves of the rocking-curve simulator."""
        return self.meta.source_format in PROFILE_FORMATS and self.reflections is not None

    def label(self) -> str:
        name = self.meta.origin.name if self.meta.origin else "?"
        return f"Block {self.block_id}: {name}" if self.block_id is not None else name


KINDS = {"jana": "JANA job", "pets2": "PETS2 job", "cif_pets": "cif_pets", "rprof": "Reflection profiles",
         "rocking": "Rocking curves"}
PROFILE_FORMATS = ("rprof", "rocking")
