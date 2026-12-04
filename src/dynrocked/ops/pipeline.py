"""Standard preparation after loading (what DynRock's implement_block did)."""
from ..core.datasets import Dataset
from .derive import complete_columns
from .geometry import update_geometry
from .rfactors import update_r_factors

# formats whose reflection geometry is read from the file (profiles) or that have no reflections
NO_GEOMETRY = ("pets2", "rprof", "rocking")


def prepare(ds: Dataset) -> Dataset:
    if ds.reflections is None:
        return ds
    ds = complete_columns(ds)
    if "Fo" in ds.reflections:                          # no R factors for calculated intensities alone
        ds = update_r_factors(ds)
    return ds if ds.meta.source_format in NO_GEOMETRY else update_geometry(ds)
