"""DynRockED - electron-diffraction toolkit (successor of DynRock).

Layering: core / io / ops know nothing about GUI or command line.
"""
__version__ = "0.1.0"

from .core.datasets import BlockMeta, Dataset
from .core.session import Session

__all__ = ["BlockMeta", "Dataset", "Session", "__version__"]
