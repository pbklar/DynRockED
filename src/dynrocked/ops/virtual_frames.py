"""Virtual (merged) frames <-> real frames. A virtual frame i covers `merge` real frames; the next one
starts `step` frames later. A negative step is the number of overlapping frames (step = merge + step)."""
from __future__ import annotations

from typing import List, Tuple


def _step(merge: int, step: int) -> int:
    if merge < 1:
        raise ValueError("merge must be at least 1")
    if step < 0:
        step = merge + step
    if step < 1:
        raise ValueError("step must be at least 1 (a negative step must be larger than -merge)")
    return step


def virtual2real(virtual_id: int, merge: int, step: int) -> Tuple[int, int]:
    """First and last real frame (numbering from 1) of a virtual frame (numbering from 1)."""
    step = _step(merge, step)
    if virtual_id < 1:
        raise ValueError("virtual frame ids start at 1")
    i = virtual_id - 1
    return i * step + 1, i * step + merge


def real2virtual(frame_id: int, merge: int, step: int) -> List[int]:
    """Ids of all virtual frames that contain a real frame."""
    step = _step(merge, step)
    if frame_id < 1:
        raise ValueError("frame ids start at 1")
    virtual_id = max(1, -(-(frame_id - merge) // step) + 1)       # first virtual frame whose last real frame is >= frame_id
    found: List[int] = []
    start, end = virtual2real(virtual_id, merge, step)
    while start <= frame_id <= end:
        found.append(virtual_id)
        virtual_id += 1
        start, end = virtual2real(virtual_id, merge, step)
    return found
