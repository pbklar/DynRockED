"""Thread-to-UI bridge: worker threads post callables, the Tk main thread runs them.

Tk must only be touched from the main thread. Logging, session events and task results coming from
worker threads therefore go through this queue (polled with `after`).
"""
from __future__ import annotations

import logging
import queue
import tkinter as tk
from typing import Callable

log = logging.getLogger("dynrocked.gui")


class UiQueue:
    def __init__(self, root: tk.Misc, interval_ms: int = 40):
        self._root = root
        self._q: queue.Queue = queue.Queue()
        self._interval = interval_ms
        self._closed = False
        self._job = None
        self._schedule()

    def post(self, fn: Callable, *args) -> None:
        """Thread-safe."""
        self._q.put((fn, args))

    def drain(self) -> int:
        """Run everything queued so far (main thread). Returns the number of callbacks run."""
        n = 0
        while True:
            try:
                fn, args = self._q.get_nowait()
            except queue.Empty:
                return n
            n += 1
            try:
                fn(*args)
            except Exception:
                log.exception("error in UI callback")

    def idle(self) -> bool:
        return self._q.empty()

    def close(self) -> None:
        self._closed = True
        if self._job is not None:
            try:
                self._root.after_cancel(self._job)
            except tk.TclError:
                pass

    def _tick(self) -> None:
        if self._closed:
            return
        self.drain()
        self._schedule()

    def _schedule(self) -> None:
        try:
            self._job = self._root.after(self._interval, self._tick)
        except tk.TclError:                      # window already destroyed
            self._closed = True
