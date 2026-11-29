"""CPU simulator: the "basic version" of unigpu, usable without any GPU.

It runs kernels in pure Python. It is slow, but the whole programming model
is respected: grid, blocks, barriers, shared memory, atomics. On top of that,
the simulator helps learning: it detects out-of-bounds accesses, divergent
barriers and deadlocks, and ``print()`` and ``breakpoint()`` work inside kernels.
"""

from .driver import SimBuffer, SimDriver, SimStream
from .provider import SimDevice, SimPlatform, SimProvider

__all__ = ["SimBuffer", "SimDevice", "SimDriver", "SimPlatform", "SimProvider", "SimStream"]
