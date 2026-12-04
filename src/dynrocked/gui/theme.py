"""Look and feel: DPI awareness and ttk theme (sv-ttk if installed, else the best built-in theme)."""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk


PALETTES = {
    "light": dict(ok="#0f7b0f", error="#c42b1c", info="#0f6cbd", warn="#b25e00", muted="#707070", time="#8a8a8a"),
    "dark": dict(ok="#6ccb5f", error="#ff7b72", info="#60cdff", warn="#fcb040", muted="#a0a0a0", time="#8a8a8a"),
}
_current = "light"


def color(key: str) -> str:
    """Colour for the active theme: ok, error, info, warn, muted, time."""
    return PALETTES[_current][key]


def current() -> str:
    """'light' or 'dark' (what apply_theme actually set)."""
    return _current


def enable_dpi_awareness() -> None:
    """Crisp text on high-DPI Windows displays. Call before the first Tk window is created."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def has_sv_ttk() -> bool:
    try:
        import sv_ttk  # noqa: F401
    except ImportError:
        return False
    return True


def apply_theme(root: tk.Misc, name: str = "light") -> str:
    """Returns the name of the theme in use."""
    global _current
    style = ttk.Style(root)
    _current = "dark" if name == "dark" and has_sv_ttk() else "light"
    if has_sv_ttk():
        import sv_ttk
        sv_ttk.set_theme(_current)
        return f"sv-ttk {_current}"
    for candidate in ("vista", "xpnative", "clam"):
        if candidate in style.theme_names():
            style.theme_use(candidate)
            break
    return style.theme_use()
