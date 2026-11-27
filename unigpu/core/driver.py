"""Driver of a device (equivalent of a CUDA or OpenCL context).

The driver is split into three interfaces (interface segregation):

* :class:`MemoryManager`: allocation and transfers;
* :class:`StreamManager`: streams, events, synchronization;
* :class:`KernelExecutor`: kernel launch and inspection.

Each backend provides a :class:`Driver` class that implements all of them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence, Tuple

import numpy as np

from ..errors import UnigpuError
from .memory import MIN_ALLOCATION, Buffer, DeviceArray
from .options import JitOptions
from .streams import Event, Stream

if TYPE_CHECKING:  # pragma: no cover
    from .device import Device
    from .launch import LaunchConfig


class KernelSpec(Protocol):
    """What a driver needs to know about a kernel (implemented by :class:`unigpu.Kernel`)."""

    py_func: Callable[..., Any]
    options: JitOptions
    signatures: Tuple[Any, ...]
    raw_signatures: Tuple[str, ...]

    def argument_types(self, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
        """Argument types (declared signature or inferred types)."""


class MemoryManager(ABC):
    """Memory allocation and transfers."""

    @abstractmethod
    def allocate(self, nbytes: int) -> Buffer:
        """Allocate a buffer of at least ``nbytes`` bytes."""

    @abstractmethod
    def resolve_stream(self, stream: Any) -> Stream:
        """Stream designated by ``stream`` (``0`` or ``None``: default stream)."""

    def device_array(self, shape: Any, dtype: Any = np.float64) -> DeviceArray:
        """Uninitialized array (``cuda.device_array``)."""
        dtype = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64))
        buffer = self.allocate(max(size * dtype.itemsize, MIN_ALLOCATION))
        return DeviceArray(self, buffer, shape, dtype)

    def to_device(self, ary: Any, stream: Any = 0) -> DeviceArray:
        """Allocate an array and copy ``ary`` into it (``cuda.to_device``)."""
        host = np.ascontiguousarray(ary)
        array = self.device_array(host.shape, host.dtype)
        array.copy_to_device(host, stream)
        return array


class StreamManager(ABC):
    """Streams, events and synchronization."""

    @property
    @abstractmethod
    def default_stream(self) -> Stream:
        """Default stream."""

    @abstractmethod
    def create_stream(self) -> Stream:
        """New stream."""

    @abstractmethod
    def create_event(self, timing: bool = True) -> Event:
        """New event."""

    def synchronize(self) -> None:
        """Wait until every command of the device has completed."""
        self.default_stream.synchronize()


class KernelExecutor(ABC):
    """Kernel launch and inspection."""

    @abstractmethod
    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        """Launch ``kernel`` (arguments already transferred: DeviceArray or scalars)."""

    @abstractmethod
    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Code generated for these arguments (OpenCL C, Metal, PTX, Python source...)."""


class Driver(MemoryManager, StreamManager, KernelExecutor):
    """Complete driver of a device."""

    def __init__(self, device: Device):
        self.device = device

    def resolve_stream(self, stream: Any) -> Stream:
        if stream is None or (isinstance(stream, int) and stream == 0):
            return self.default_stream
        if not isinstance(stream, Stream) or stream.driver is not self:
            raise UnigpuError("this stream does not belong to device "
                              f"{self.device.key} (create it with unigpu.stream())")
        return stream

    def own(self, array: DeviceArray) -> DeviceArray:
        """Check that ``array`` was allocated by this driver.

        :raises UnigpuError: otherwise.
        """
        if array.driver is not self:
            raise UnigpuError(f"this array was allocated on {array.device.key}, not on "
                              f"{self.device.key}")
        return array

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.device.key}>"

