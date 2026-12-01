"""The "unigpu" platform: the CPU simulator, available everywhere without dependencies."""

from __future__ import annotations

import os
from typing import List

from ...core.device import Device, DeviceSpecs, DeviceType, Platform
from ...core.dims import Extent3
from ...core.provider import PlatformProvider
from .driver import SimDriver
from .analysis import uses_barrier
from .checked import MemoryState
from .cooperative import CooperativeCompiler
from .cooperative_block import CooperativeBlock
from .cooperative_thread import GeneratorThread
from .executor import GridExecutor, SequentialBlock, ThreadedBlock
from .loops import KeptLoops, LoopRewriter
from .pace import GrowingPace
from .planner import Execution, ExecutionPlanner
from .progress import RepeatedState
from .thread_progress import LoopsProgress

#: Limits of the simulator (those of a common NVIDIA GPU).
MAX_THREADS_PER_BLOCK = 1024
MAX_BLOCK_DIMS = Extent3(1024, 1024, 64)
SHARED_MEMORY_PER_BLOCK = 48 * 1024


def _physical_memory() -> int:
    """Ask the system for the size of the memory of the computer.

    :return: size in bytes, 0 if the system does not give it (Windows).
    """
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0


def thread_progress(memory: MemoryState) -> LoopsProgress:
    """Make the progress of a thread, which compares its states at a growing pace.

    :param memory: what the thread reads and writes.
    :return: progress of a thread that has not started.
    """
    return LoopsProgress(memory, RepeatedState, GrowingPace)


def execution_planner() -> ExecutionPlanner:
    """Assemble the choice of the way to run each kernel. The compiler that follows the loops comes
    first; the other one only rewrites the barriers.

    :return: the planner, with its own caches.
    """
    strategies = {Execution.SEQUENTIAL: SequentialBlock(),
                  Execution.COOPERATIVE: CooperativeBlock(GeneratorThread, thread_progress,
                                                          RepeatedState),
                  Execution.THREADED: ThreadedBlock()}
    compilers = [CooperativeCompiler(LoopRewriter), CooperativeCompiler(KeptLoops)]
    return ExecutionPlanner(compilers, strategies, uses_barrier)


def grid_executor() -> GridExecutor:
    """Assemble the execution of the grids by the simulator (its composition root).

    :return: the executor.
    """
    return GridExecutor(execution_planner())


class SimDevice(Device["SimPlatform"]):
    """The CPU, seen as a simulated GPU."""

    def create_driver(self) -> SimDriver:
        """Create a driver with its own executor, and so its own caches."""
        return SimDriver(self, grid_executor())


class SimPlatform(Platform):
    """Platform of the simulator (a single device)."""

    def __init__(self):
        """Describe the only platform of the simulator."""
        super().__init__("sim", 0, ("unigpu simulator", "unigpu", "Python"))

    def _discover_devices(self) -> List[SimDevice]:
        """Describe the CPU with the limits of a common NVIDIA GPU."""
        info = DeviceSpecs(
            name="CPU simulator (Python)", vendor="unigpu",
            device_type=DeviceType.SIMULATOR, compute_units=os.cpu_count() or 1,
            max_threads_per_block=MAX_THREADS_PER_BLOCK, max_block_dims=MAX_BLOCK_DIMS,
            shared_memory_per_block=SHARED_MEMORY_PER_BLOCK, global_memory=_physical_memory(),
            supports_float64=True, driver_version="simulator")
        return [SimDevice(self, 0, info)]


class SimProvider(PlatformProvider):
    """Provide the platform of the simulator (always available)."""

    backend = "sim"
    label = "CPU simulator (pure Python, no dependency)"

    def _discover_platforms(self) -> List[SimPlatform]:
        """Create the platform without asking any driver."""
        return [SimPlatform()]
