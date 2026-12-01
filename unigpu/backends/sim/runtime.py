"""Execution of the GPU primitives in the simulator (implements :class:`KernelRuntime`)."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np

from ...core.dims import Dim3
from ...errors import LaunchError
from ...lang.runtime import AtomicUpdate, Geometry, KernelRuntime
from .barrier import BlockBarrier
from .checked import MemoryState, checked

#: Number of threads of a warp, as on NVIDIA GPUs.
WARP_SIZE = 32


class BlockState(ABC):
    """State shared by the threads of a block: barriers and shared memory."""

    barrier: BlockBarrier
    #: State of the whole memory of the launch.
    memory: MemoryState
    #: Dynamic shared memory, as bytes.
    dynamic_shared: np.ndarray

    @abstractmethod
    def shared_array(self, site: Any, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Give the shared array of a call, created by the first thread that reaches it.

        :param site: identity of the call in the kernel.
        :param shape: dimensions of the array.
        :param dtype: type of its elements.
        :return: the same array for every thread of the block.
        """


class SharedBlock(BlockState):
    """Block whose shared arrays are created on first use, under a lock.

    :param barrier: barriers between the threads of the block, and of each warp.
    :param dynamic_shared_bytes: size of the dynamic shared memory.
    :param memory: state of the whole memory of the launch.
    """

    def __init__(self, barrier: BlockBarrier, dynamic_shared_bytes: int, memory: MemoryState):
        """Allocate the dynamic shared memory, filled with zeros."""
        self.barrier = barrier
        self.memory = memory
        self.dynamic_shared = np.zeros(dynamic_shared_bytes, np.uint8)
        self._arrays: Dict[Any, np.ndarray] = {}
        self._lock = threading.Lock()

    def shared_array(self, site: Any, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Create the array under the lock, filled with zeros: the system threads of a block may ask
        for it together."""
        with self._lock:
            array = self._arrays.get(site)
            if array is None:
                array = self._arrays[site] = checked(np.zeros(shape, dtype),
                                                           self.memory)
            return array


class ThreadRuntime(KernelRuntime):
    """GPU primitives for one simulated thread.

    :param geometry: values of ``threadIdx``, ``blockIdx``, ``blockDim``, ``gridDim``.
    :param block: state shared by the threads of the block.
    :param atomic_lock: lock shared by every thread of the launch.
    """

    block: BlockState

    def __init__(self, geometry: Dict[Geometry, Dim3], block: BlockState,
                 atomic_lock: threading.Lock):
        """Keep the position of the thread and what it shares with the others."""
        self._geometry = geometry
        self.block = block
        self._atomic_lock = atomic_lock

    def geometry(self, kind: Geometry) -> Dim3:
        """Read the values given to the constructor."""
        return self._geometry[kind]

    @property
    def warp(self) -> int:
        """Index of the warp of the thread within its block."""
        return self._linear_index() // WARP_SIZE

    def warpsize(self) -> int:
        """The same size for every kernel: ``WARP_SIZE``."""
        return WARP_SIZE

    def laneid(self) -> int:
        """Number the threads of the block in order, 32 per warp."""
        return self._linear_index() % WARP_SIZE

    def _linear_index(self) -> int:
        """Number the thread within its block, x varying first.

        :return: index from 0 to the number of threads of the block, excluded.
        """
        thread, block = self._geometry[Geometry.THREAD_IDX], self._geometry[Geometry.BLOCK_DIM]
        return (thread.z * block.y + thread.y) * block.x + thread.x

    def syncthreads(self) -> None:
        """Wait at the barrier of the block, without any contribution. This is for the system
        threads: in the generator version of a kernel, the barriers are ``yield``."""
        self.block.barrier.wait()

    def syncwarp(self) -> None:
        """Wait at the barrier of the warp of the thread, as :meth:`syncthreads` does."""
        self.block.barrier.wait_warp(self.warp)

    def syncthreads_count(self, predicate: bool) -> int:
        """Wait at the barrier of the block, with a contribution of 1 or 0."""
        return self.block.barrier.wait(int(predicate))

    def shared_array(self, shape: Tuple[int, ...], dtype: np.dtype, site: Any) -> np.ndarray:
        """Ask the block, which shares the array between its threads."""
        return self.block.shared_array(site, shape, dtype)

    def dynamic_shared_array(self, dtype: np.dtype) -> np.ndarray:
        """See the bytes of the block with another type, if they hold whole elements."""
        memory = self.block.dynamic_shared
        if memory.size % dtype.itemsize:
            raise LaunchError(f"dynamic shared memory ({memory.size} bytes) is not a multiple "
                              f"of the size of a {dtype}")
        return checked(memory.view(dtype), self.block.memory)

    def local_array(self, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Create a checked array, filled with zeros."""
        return checked(np.zeros(shape, dtype), self.block.memory)

    def atomic_update(self, ary: np.ndarray, index: Any, update: AtomicUpdate) -> Any:
        """Read and write under the lock of the launch: the atomic operations of all the blocks go
        one after the other."""
        with self._atomic_lock:
            old = ary[index]
            ary[index] = update(old)
            return old
