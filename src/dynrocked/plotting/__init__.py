"""Figure builders (matplotlib). Imported lazily: the CLI and the core never need matplotlib to start."""
from ..ops.plotdata import R_FACTOR, PlotError, Series
from .figures import frames_figure, profile_figure, reflections_figure, series_figure

__all__ = ["R_FACTOR", "PlotError", "Series", "frames_figure", "profile_figure", "reflections_figure",
           "series_figure"]
