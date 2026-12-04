"""Session: holds the loaded datasets and notifies listeners (GUI, CLI) about changes.

Replaces the dictionaries that lived on the wx frame in DynRock.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List

from .datasets import Dataset

log = logging.getLogger("dynrocked")


class Session:
    def __init__(self):
        self.datasets: Dict[int, Dataset] = {}
        self._listeners: List[Callable[[str, int], None]] = []

    # --- change notification ------------------------------------------------------
    def subscribe(self, callback: Callable[[str, int], None]) -> None:
        """callback(event, block_id) with event in {'added', 'removed', 'changed'}."""
        self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[str, int], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _emit(self, event: str, block_id: int) -> None:
        for cb in list(self._listeners):
            cb(event, block_id)

    # --- content ------------------------------------------------------------------
    def next_id(self) -> int:
        return max(self.datasets, default=0) + 1

    def add(self, dataset: Dataset, block_id: int | None = None) -> int:
        bid = self.next_id() if block_id is None else block_id
        if bid in self.datasets:
            raise ValueError(f"block id {bid} already in use")
        dataset.meta.block_id = bid
        self.datasets[bid] = dataset
        log.info("Added %s", dataset.label())
        self._emit("added", bid)
        return bid

    def replace(self, block_id: int, dataset: Dataset) -> None:
        dataset.meta.block_id = block_id
        self.datasets[block_id] = dataset
        self._emit("changed", block_id)

    def remove(self, block_id: int) -> None:
        del self.datasets[block_id]
        self._emit("removed", block_id)

    def copy(self, block_id: int, new_id: int | None = None) -> int:
        return self.add(self.datasets[block_id].copy(), new_id)

    def load(self, path) -> List[int]:
        """Read a file or JANA job, prepare the datasets (derived columns, R factors, geometry)."""
        from ..io.registry import load as load_datasets
        from ..ops.pipeline import prepare

        ids = []
        for ds in load_datasets(Path(path)):
            ids.append(self.add(prepare(ds)))
        return ids
