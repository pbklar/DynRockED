"""Frames that should not take part in a dynamical refinement: frames without observed reflections and frames
whose R factor is an outlier (robust: above median + k * 1.4826 * MAD of the active frames of the block)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ..core.datasets import Dataset

METRICS = ("Rall", "wRall", "Robs")
MAD_TO_SIGMA = 1.4826


def frame_label(geometry) -> str:
    """'Virtual Frame ID' (continuous rotation), 'Frame ID' (precession) or 'zone_id'."""
    return {"continuous": "Virtual Frame ID", "precession": "Frame ID"}.get(geometry or "", "zone_id")


def parse_frame_list(items: Iterable[str]) -> Set[Tuple[int | None, int]]:
    """'12' (frame 12 of every block) or '2:12' (frame 12 of block 2) -> {(block or None, frame)}."""
    out = set()
    for item in items:
        for part in str(item).replace(",", " ").split():
            block, sep, frame = part.partition(":")
            try:
                out.add((int(block), int(frame)) if sep else (None, int(block)))
            except ValueError:
                raise ValueError(f"frame {part!r}: use a frame number like 12 or block:frame like 2:12") from None
    return out


@dataclass
class FrameCheck:
    table: pd.DataFrame            # block zone_id active Nobs Nall Robs Rall wRall reason deactivate
    limits: Dict[int, float]       # block -> outlier limit of the metric
    metric: str
    label: str                     # how frames are called (Virtual Frame ID / Frame ID)
    notes: List[str] = field(default_factory=list)

    @property
    def suggested(self) -> pd.DataFrame:
        return self.table[self.table["deactivate"]]


def check_frames(blocks: Sequence[Dataset], metric: str = "Rall", k: float = 3.0, min_obs: int = 1,
                 also: Iterable[str] = (), keep: Iterable[str] = ()) -> FrameCheck:
    """Per-frame statistics of all blocks and the frames suggested for deactivation.
    `also` / `keep` add or remove frames by hand ('12' or 'block:12')."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    add, spare = parse_frame_list(also), parse_frame_list(keep)
    rows, limits, notes = [], {}, []
    for ds in blocks:
        f = ds.frames
        if f is None or metric not in f or "Nobs" not in f:
            raise ValueError(f"{ds.label()}: no per-frame R factors (frames and reflections with zone ids are needed)")
        block = ds.meta.source_block_id or 1
        active = (f["in_refinement"] != 0).to_numpy() if "in_refinement" in f else np.ones(len(f), bool)
        nobs = f["Nobs"].fillna(0).to_numpy(int)
        value = f[metric].to_numpy(float)
        usable = active & (nobs >= min_obs) & np.isfinite(value)
        if usable.sum() >= 3:
            med = float(np.median(value[usable]))
            mad = float(np.median(np.abs(value[usable] - med))) * MAD_TO_SIGMA
            limit = med + k * mad
        else:
            limit = np.inf
            notes.append(f"block {block}: fewer than 3 usable frames, no outlier test")
        limits[block] = limit
        for i, zid in enumerate(f["zone_id"].to_numpy(int)):
            reason = ""
            if active[i] and nobs[i] < min_obs:
                reason = "no observed reflections" if nobs[i] == 0 else f"only {nobs[i]} observed"
            elif active[i] and np.isfinite(value[i]) and value[i] > limit:
                reason = f"{metric} outlier"
            if active[i] and ((block, zid) in add or (None, zid) in add):
                reason = reason or "chosen by hand"
            if reason and ((block, zid) in spare or (None, zid) in spare):
                reason = ""
            rows.append({"block": block, "zone_id": int(zid), "active": bool(active[i]), "Nobs": int(nobs[i]),
                         "Nall": int(f["Nall"].iat[i]) if "Nall" in f else 0, "Robs": float(f["Robs"].iat[i]) if "Robs" in f else np.nan,
                         "Rall": float(f["Rall"].iat[i]), "wRall": float(f["wRall"].iat[i]) if "wRall" in f else np.nan,
                         "reason": reason, "deactivate": bool(reason)})
    geometry = blocks[0].meta.geometry if blocks else None
    return FrameCheck(pd.DataFrame(rows), limits, metric, frame_label(geometry), notes)


def report(check: FrameCheck) -> str:
    t = check.table
    lines = []
    for block, g in t.groupby("block"):
        off = int((~g["active"]).sum())
        lines.append(f"Block {block}: {len(g)} frames, {off} already deactivated, {check.metric} outlier limit "
                     f"{100 * check.limits[block]:.2f} %" if np.isfinite(check.limits[block]) else
                     f"Block {block}: {len(g)} frames, {off} already deactivated, no outlier limit")
    s = check.suggested
    if s.empty:
        lines.append("No frames to deactivate.")
    else:
        lines.append(f"Suggested for deactivation ({len(s)}):")
        lines.append(f"Block {check.label:>16}   Nobs   Nall    Robs    Rall   wRall   reason")
        for r in s.itertuples():
            lines.append(f"{r.block:5d} {r.zone_id:16d} {r.Nobs:6d} {r.Nall:6d} {100 * r.Robs:7.2f} {100 * r.Rall:7.2f} "
                         f"{100 * r.wRall:7.2f}   {r.reason}")
    lines += [f"Note: {n}" for n in check.notes]
    return "\n".join(lines)
