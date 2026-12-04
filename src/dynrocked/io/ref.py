"""JANA .ref files (refinement report): R factors, number of reflections and parameters, runtime-free summary."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_NUM = r"([-+]?\d+\.?\d*|NaN|\*+)"


@dataclass
class RefBlock:
    label: str
    n_obs: Optional[int] = None
    n_all: Optional[int] = None
    r_obs: Optional[float] = None
    r_all: Optional[float] = None
    wr_all: Optional[float] = None


@dataclass
class RefSummary:
    path: Path
    n_all: Optional[int] = None
    n_obs: Optional[int] = None
    n_parameters: Optional[int] = None
    gof_obs: Optional[float] = None
    gof_all: Optional[float] = None
    r_obs: Optional[float] = None
    wr_obs: Optional[float] = None
    r_all: Optional[float] = None
    wr_all: Optional[float] = None
    cycles: int = 0                                  # number of cycle lines in the R-factor overview
    multiblock: bool = False
    blocks: List[RefBlock] = field(default_factory=list)
    complete: bool = False                           # the 'last screen information window' was found

    @property
    def name(self) -> str:
        return self.path.stem


def _float(text: str) -> Optional[float]:
    try:
        return float(text)
    except ValueError:
        return None


def read_ref(path) -> RefSummary:
    """Parse the final R factors of a JANA .ref file (single- and multi-block refinements)."""
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()
    s = RefSummary(path=path)

    for i, line in enumerate(lines):
        if not line.startswith("Last screen information window"):
            continue
        for ln in lines[i + 1:i + 40]:
            if ln.startswith("***"):
                break
            if not ln.startswith("|"):
                continue
            m = re.match(r"\|(?:R factors :|Overall R factors)\s*\[(\d+)=(\d+)\+(\d+)/(\d+)\]", ln)
            if m:
                s.n_all, s.n_obs, s.n_parameters = int(m.group(1)), int(m.group(2)), int(m.group(4))
                s.multiblock = ln.startswith("|Overall")
            m = re.match(r"\|GOF\(obs\)=\s*" + _NUM + r"\s+GOF\(all\)=\s*" + _NUM, ln)
            if m:
                s.gof_obs, s.gof_all = _float(m.group(1)), _float(m.group(2))
            m = re.match(r"\|R\(obs\)=\s*" + _NUM + r"\s+wR\(obs\)=\s*" + _NUM + r"\s+R\(all\)=\s*" + _NUM
                         + r"\s+wR\(all\)=\s*" + _NUM, ln)
            if m:                                           # the last such line wins (multi-block)
                s.r_obs, s.wr_obs, s.r_all, s.wr_all = (_float(g) for g in m.groups())
        s.complete = s.n_all is not None and s.r_obs is not None
        break

    for i, line in enumerate(lines):
        if line.startswith("* R-factors overview *"):
            cycles = 0
            label = ""
            for ln in lines[i + 2:]:
                if ln.startswith("***"):
                    break
                tok = ln.split()
                if ln.startswith("Block"):
                    label = ln.split("->")[0].strip()
                elif ln.startswith("#") and ":" in ln:
                    label = "Block" + ln[1:].split(":")[0]
                elif len(tok) in (9, 17) and tok[0].isdigit():
                    cycles += 1
                    if len(tok) == 9 and label:             # per-block lines of multi-block refinements
                        _, robs, _, rall, wrall, nobs, nall, _, _ = tok
                        s.blocks.append(RefBlock(label, int(nobs), int(nall), _float(robs), _float(rall), _float(wrall)))
            s.cycles = cycles
            break
    return s
