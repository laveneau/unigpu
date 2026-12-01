"""Execution backends.

Order of discovery (and of preference between devices of the same type):
CUDA, HIP, Metal, OpenCL, simulator.
"""

from typing import List

from ..core.provider import PlatformProvider
from .metal import MetalProvider
from .numba_backend import cuda_provider, hip_provider
from .opencl import OpenCLProvider
from .sim import SimProvider


def default_providers() -> List[PlatformProvider]:
    """Create the providers used by default.

    :return: a provider per backend, in the order of discovery.
    """
    return [cuda_provider(), hip_provider(), MetalProvider(), OpenCLProvider(), SimProvider()]


__all__ = ["MetalProvider", "OpenCLProvider", "SimProvider", "cuda_provider",
           "default_providers", "hip_provider"]
