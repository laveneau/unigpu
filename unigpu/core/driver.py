"""Driver of a device (equivalent of a CUDA or OpenCL context).

The driver is split into three interfaces (interface segregation):

* :class:`MemoryManager`: allocation and transfers;
* :class:`StreamManager`: streams, events, synchronization;
* :class:`KernelExecutor`: kernel launch and inspection.

The first two share :class:`DeviceContext` (the device, and the stream that a
value designates): device arrays depend on a :class:`MemoryManager`, streams
and events on a :class:`StreamManager`. Each backend provides a
:class:`Driver` class that implements all of them, for its family of types
(its buffers, streams and events: :mod:`unigpu.core.families`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Generic, Protocol, Sequence, Tuple, cast

import numpy as np

from ..errors import UnigpuError
from .families import BufferT, EventT, StreamT
from .memory import MIN_ALLOCATION, ContiguousDeviceArray, DeviceArray
from .options import JitOptions
from .streams import Stream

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


class DeviceContext(ABC, Generic[StreamT]):
    """What the memory and the streams of a driver share: the device, and the
    stream that a value designates."""

    @property
    @abstractmethod
    def device(self) -> Device[Any]:
        """Device of the driver."""

    @abstractmethod
    def resolve_stream(self, stream: Any) -> StreamT:
        """Stream designated by ``stream`` (``0`` or ``None``: default stream)."""


class MemoryManager(DeviceContext[StreamT], Generic[BufferT, StreamT]):
    """Memory allocation and transfers."""

    @abstractmethod
    def allocate(self, nbytes: int) -> BufferT:
        """Allocate a buffer of at least ``nbytes`` bytes."""

    def own(self, array: DeviceArray[Any, Any]) -> DeviceArray[BufferT, StreamT]:
        """``array``, if this manager allocated it (its buffer is then one of ours).

        :raises UnigpuError: otherwise.
        """
        if array.driver is not self:
            raise UnigpuError(f"this array was allocated on {array.driver.device.key}, not on "
                              f"{self.device.key}")
        return cast("DeviceArray[BufferT, StreamT]", array)

    def device_array(self, shape: Any, dtype: Any = np.float64) -> DeviceArray[BufferT, StreamT]:
        """Uninitialized array (``cuda.device_array``)."""
        dtype = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64))
        buffer = self.allocate(max(size * dtype.itemsize, MIN_ALLOCATION))
        return ContiguousDeviceArray(self, buffer, shape, dtype)

    def to_device(self, ary: Any, stream: Any = 0) -> DeviceArray[BufferT, StreamT]:
        """Allocate an array and copy ``ary`` into it (``cuda.to_device``)."""
        host = np.ascontiguousarray(ary)
        array = self.device_array(host.shape, host.dtype)
        array.copy_to_device(host, stream)
        return array


class StreamManager(DeviceContext[StreamT], Generic[StreamT, EventT]):
    """Streams, events and synchronization."""

    @property
    @abstractmethod
    def default_stream(self) -> StreamT:
        """Default stream."""

    @abstractmethod
    def create_stream(self) -> StreamT:
        """New stream."""

    @abstractmethod
    def create_event(self, timing: bool = True) -> EventT:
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


class Driver(MemoryManager[BufferT, StreamT], StreamManager[StreamT, EventT], KernelExecutor):
    """Complete driver of a device."""

    def __init__(self, device: Device[Any]):
        self._device = device

    @property
    def device(self) -> Device[Any]:
        return self._device

    def resolve_stream(self, stream: Any) -> StreamT:
        if stream is None or (isinstance(stream, int) and stream == 0):
            return self.default_stream
        if not isinstance(stream, Stream) or stream.driver is not self:
            raise UnigpuError("this stream does not belong to device "
                              f"{self.device.key} (create it with unigpu.stream())")
        return cast(StreamT, stream)  # created by this driver: one of its streams

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.device.key}>"

