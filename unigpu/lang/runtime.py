"""Execution contract of the kernel language's primitives.

The primitives (``threadIdx``, ``syncthreads``...) do not know *how* they
run: they delegate to the :class:`KernelRuntime` active for the current
Python thread (dependency inversion principle). Only an *interpreted*
backend, such as the simulator, installs one. Compiled backends (CUDA,
OpenCL, Metal...) translate the primitives and never run them in Python.
"""

from __future__ import annotations

import enum
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Tuple

import numpy as np

from ..core.dims import Dim3
from ..errors import KernelContextError


class Geometry(enum.Enum):
    """The four triples describing the position of a thread in the grid."""

    THREAD_IDX = "threadIdx"
    BLOCK_IDX = "blockIdx"
    BLOCK_DIM = "blockDim"
    GRID_DIM = "gridDim"


#: Function ``(old value) -> new value`` of an atomic operation.
AtomicUpdate = Callable[[Any], Any]


class KernelRuntime(ABC):
    """Execution of the GPU primitives for *one* interpreted GPU thread."""

    @abstractmethod
    def geometry(self, kind: Geometry) -> Dim3:
        """Value of ``threadIdx``, ``blockIdx``, ``blockDim`` or ``gridDim``."""

    @abstractmethod
    def warpsize(self) -> int:
        """Number of threads of a warp."""

    @abstractmethod
    def laneid(self) -> int:
        """Index of the thread within its warp (0 ... ``warpsize() - 1``)."""

    @abstractmethod
    def syncthreads(self) -> None:
        """Barrier between the threads of the block."""

    @abstractmethod
    def syncwarp(self) -> None:
        """Barrier between the threads of the warp."""

    @abstractmethod
    def syncthreads_count(self, predicate: bool) -> int:
        """Barrier returning the number of threads of the block for which ``predicate`` is true."""

    @abstractmethod
    def shared_array(self, shape: Tuple[int, ...], dtype: np.dtype, site: Any) -> np.ndarray:
        """Array in shared memory, common to the block, identified by its call site."""

    @abstractmethod
    def dynamic_shared_array(self, dtype: np.dtype) -> np.ndarray:
        """Typed view of the dynamic shared memory (size set at launch)."""

    @abstractmethod
    def local_array(self, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Array private to the thread."""

    @abstractmethod
    def atomic_update(self, ary: np.ndarray, index: Any, update: AtomicUpdate) -> Any:
        """Apply ``update`` to ``ary[index]`` atomically; return the old value."""


_state = threading.local()


def current_runtime() -> KernelRuntime:
    """Runtime of the current thread.

    :raises KernelContextError: if called outside a kernel.
    """
    runtime = getattr(_state, "runtime", None)
    if runtime is None:
        raise KernelContextError(
            "GPU primitives (threadIdx, syncthreads, shared.array...) can only be "
            "used inside a running @unigpu.jit kernel")
    return runtime


@contextmanager
def activated(runtime: KernelRuntime) -> Iterator[KernelRuntime]:
    """Install ``runtime`` for the current thread for the duration of the ``with`` block."""
    previous = getattr(_state, "runtime", None)
    _state.runtime = runtime
    try:
        yield runtime
    finally:
        _state.runtime = previous
