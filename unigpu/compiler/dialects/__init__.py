"""Target languages of the translator."""

from typing import Dict, Type

from .base import Dialect
from .metal import MetalDialect
from .opencl import OpenCLDialect

#: Available dialects, by target name.
DIALECTS: Dict[str, Type[Dialect]] = {"opencl": OpenCLDialect, "metal": MetalDialect}

__all__ = ["DIALECTS", "Dialect", "MetalDialect", "OpenCLDialect"]
