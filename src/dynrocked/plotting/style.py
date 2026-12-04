"""Colours and chart chrome for light and dark surfaces (categorical order is fixed, never cycled
by hue: series 9+ reuse the colours with a different marker)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Look:
    surface: str
    ink: str            # titles, axis labels
    ink2: str           # tick labels, legend text
    grid: str
    axis: str
    series: tuple


LIGHT = Look(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7",
             series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"))
DARK = Look(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#2c2c2a", axis="#383835",
            series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"))
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")


def look(theme: str) -> Look:
    return DARK if theme == "dark" else LIGHT
