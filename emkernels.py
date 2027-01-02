"""Allow importing the flat source checkout under its installed package name."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent)]
__package__ = __name__

from .registry import get_operator, list_implementations, list_operators
from .ops import fdfd, fdtd
from .ops import material
from .ops import fem
from .ops import linalg
from .ops import fdfd
from .ops import geophysics
from .ops import postprocess
