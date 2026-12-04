"""Run long operations in a worker thread so the window stays responsive."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from .uiqueue import UiQueue

log = logging.getLogger("dynrocked.gui")


class TaskRunner:
    """One task at a time. Callbacks (`on_done`, `on_error`, `on_state`) run in the main thread."""

    def __init__(self, ui: UiQueue, on_state: Optional[Callable[[bool, str], None]] = None):
        self.ui = ui
        self.busy = False
        self.label = ""
        self._on_state = on_state

    def run(self, label: str, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
            on_error: Callable[[Exception], None] | None = None) -> bool:
        if self.busy:
            return False
        self.busy, self.label = True, label
        if self._on_state:
            self._on_state(True, label)

        def work():
            try:
                result = fn()
            except Exception as exc:                       # reported in the main thread
                self.ui.post(self._finish, None, exc, on_done, on_error)
            else:
                self.ui.post(self._finish, result, None, on_done, on_error)

        threading.Thread(target=work, name=f"dynrocked-task-{label}", daemon=True).start()
        return True

    def _finish(self, result, exc, on_done, on_error) -> None:
        self.busy, self.label = False, ""
        if self._on_state:
            self._on_state(False, "")
        if exc is None:
            if on_done:
                on_done(result)
        elif on_error:
            on_error(exc)
        else:
            log.error("task failed: %s", exc)
