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
        """Give the position of the thread, or the size of the blocks or of the grid.

        :param kind: which one.
        :return: value of ``threadIdx``, ``blockIdx``, ``blockDim`` or ``gridDim``.
        """

    @abstractmethod
    def warpsize(self) -> int:
        """Give the size of the warps.

        :return: number of threads of a warp.
        """

    @abstractmethod
    def laneid(self) -> int:
        """Give the position of the thread within its warp.

        :return: index from 0 to ``warpsize() - 1``.
        """

    @abstractmethod
    def syncthreads(self) -> None:
        """Barrier between the threads of the block."""

    @abstractmethod
    def syncwarp(self) -> None:
        """Barrier between the threads of the warp."""

    @abstractmethod
    def syncthreads_count(self, predicate: bool) -> int:
        """Barrier between the threads of the block, which counts some of them.

        :param predicate: is this thread counted?
        :return: number of threads of the block for which ``predicate`` is true.
        """

    @abstractmethod
    def shared_array(self, shape: Tuple[int, ...], dtype: np.dtype, site: Any) -> np.ndarray:
        """Give an array of the shared memory, common to the threads of the block.

        :param shape: dimensions of the array.
        :param dtype: type of its elements.
        :param site: identity of the call in the kernel: another call gives another array.
        :return: the same array for every thread of the block.
        """

    @abstractmethod
    def dynamic_shared_array(self, dtype: np.dtype) -> np.ndarray:
        """Give a typed view of the dynamic shared memory, whose size is set at launch.

        :param dtype: type of the elements.
        :return: one-dimensional array covering the whole memory.
        """

    @abstractmethod
    def local_array(self, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Give an array private to the thread.

        :param shape: dimensions of the array.
        :param dtype: type of its elements.
        :return: a new array.
        """

    @abstractmethod
    def atomic_update(self, ary: np.ndarray, index: Any, update: AtomicUpdate) -> Any:
        """Replace an element without any other atomic operation in between.

        :param ary: array to update.
        :param index: position of the element.
        :param update: computes the new value from the old one.
        :return: the old value.
        """


_state = threading.local()


def current_runtime() -> KernelRuntime:
    """Find the runtime of the current Python thread.

    :return: the one that :func:`activated` installed.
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
    """Install a runtime for the current Python thread, for the duration of a ``with`` block.

    :param runtime: runtime to install; the previous one comes back at the end.
    :return: context manager that gives the runtime.
    """
    previous = getattr(_state, "runtime", None)
    _state.runtime = runtime
    try:
        yield runtime
    finally:
        _state.runtime = previous
