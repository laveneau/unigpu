"""Configuration of a kernel launch: grid, block, stream, shared memory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Tuple

from ..errors import LaunchError
from .device import DeviceInfo
from .dims import Dim3, DimLike, Extent3, normalize_dim

#: Block size chosen by ``forall`` when the user gives none.
DEFAULT_FORALL_BLOCK = 256


class LaunchConfig(ABC):
    """Parameters of ``kernel[griddim, blockdim, stream, sharedmem]``.

    :ivar stream: stream of the launch (``0``: default stream).
    :ivar sharedmem: bytes of *dynamic* shared memory per block.
    """

    griddim: Dim3
    blockdim: Dim3
    stream: Any
    sharedmem: int

    @property
    @abstractmethod
    def threads_per_block(self) -> int:
        """Number of threads of a block."""

    @abstractmethod
    def check(self, info: DeviceInfo) -> None:
        """Check the configuration against the device's limits.

        :param info: characteristics of the device.
        :raises LaunchError: if a block is too large or asks for too much shared memory.
        """


@dataclass(frozen=True)
class LaunchParameters(LaunchConfig):
    """Validated parameters of one launch."""

    griddim: Dim3
    blockdim: Dim3
    stream: Any = 0
    sharedmem: int = 0

    @classmethod
    def create(cls, dims: Tuple[DimLike, DimLike], stream: Any = 0,
               sharedmem: int = 0) -> LaunchParameters:
        """Validate and normalize a configuration.

        :param dims: sizes of the grid and of a block.
        :param stream: stream of the launch (``0``: default stream).
        :param sharedmem: bytes of dynamic shared memory per block.
        :return: the validated parameters.
        :raises LaunchError: invalid dimensions or shared memory size.
        """
        if not isinstance(sharedmem, int) or isinstance(sharedmem, bool) or sharedmem < 0:
            raise LaunchError(f"dynamic shared memory must be a non-negative number of "
                              f"bytes: {sharedmem!r}")
        griddim, blockdim = dims
        return cls(normalize_dim(griddim, "the grid size"),
                   normalize_dim(blockdim, "the block size"), stream, sharedmem)

    @property
    def threads_per_block(self) -> int:
        """Product of the dimensions of the block."""
        return self.blockdim.size

    def check(self, info: DeviceInfo) -> None:
        """Check the number of threads, then each dimension, then the shared memory."""
        self._check_threads(info)
        self._check_extents(info)
        self._check_shared_memory(info)

    def _check_threads(self, info: DeviceInfo) -> None:
        """Check the number of threads of a block.

        :param info: characteristics of the device.
        :raises LaunchError: if a block has too many threads.
        """
        if self.threads_per_block > info.max_threads_per_block:
            raise LaunchError(
                f"block {tuple(self.blockdim)} too large for {info.name}: at most "
                f"{info.max_threads_per_block} threads per block")

    def _check_extents(self, info: DeviceInfo) -> None:
        """Check each dimension of a block.

        :param info: characteristics of the device.
        :raises LaunchError: if a block is too large along an axis.
        """
        for axis, (extent, limit) in enumerate(zip(self.blockdim, info.max_block_dims)):
            if extent > limit:
                raise LaunchError(f"block too large along axis {'xyz'[axis]}: {extent} > "
                                  f"{limit} for {info.name}")

    def _check_shared_memory(self, info: DeviceInfo) -> None:
        """Check the dynamic shared memory, when the device gives its limit.

        :param info: characteristics of the device.
        :raises LaunchError: if a block asks for too much shared memory.
        """
        if info.shared_memory_per_block and self.sharedmem > info.shared_memory_per_block:
            raise LaunchError(f"{self.sharedmem} bytes of shared memory requested, "
                              f"{info.shared_memory_per_block} available per block")

def forall_dims(ntasks: int, tpb: int, max_threads_per_block: int) -> Tuple[Dim3, Dim3]:
    """Choose a 1D grid covering a number of tasks (numba's ``kernel.forall``).

    :param ntasks: number of tasks, one per thread; the last block can have threads left over.
    :param tpb: threads per block (0: automatic choice).
    :param max_threads_per_block: limit of the device, for the automatic choice.
    :return: size of the grid (at least one block), then size of a block.
    :raises LaunchError: if ``ntasks`` or ``tpb`` is invalid.
    """
    if ntasks < 0 or tpb < 0:
        raise LaunchError("forall(): ntasks and tpb must be positive")
    block = tpb or min(DEFAULT_FORALL_BLOCK, max_threads_per_block)
    blocks = max(1, -(-ntasks // block))
    return Extent3(blocks), Extent3(block)
