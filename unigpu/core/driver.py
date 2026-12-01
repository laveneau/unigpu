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
from .layout import CLayout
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
        """Find the types of the arguments of a launch.

        :param args: arguments ready for the driver.
        :param default_float: type given to the Python floats.
        :return: types of the declared signature, or the inferred ones.
        """


class DeviceContext(ABC, Generic[StreamT]):
    """What the memory and the streams of a driver share: the device, and the
    stream that a value designates."""

    @property
    @abstractmethod
    def device(self) -> Device[Any]:
        """Device of the driver."""

    @abstractmethod
    def resolve_stream(self, stream: Any) -> StreamT:
        """Find the stream that a value designates.

        :param stream: a stream, or ``0`` or ``None`` for the default stream.
        :return: the stream of this driver.
        :raises UnigpuError: if it does not belong to this driver.
        """


class MemoryManager(DeviceContext[StreamT], Generic[BufferT, StreamT]):
    """Memory allocation and transfers."""

    @abstractmethod
    def allocate(self, nbytes: int) -> BufferT:
        """Allocate a buffer.

        :param nbytes: minimum size, in bytes.
        :return: the buffer, whose content is undefined.
        """

    def own(self, array: DeviceArray[Any, Any]) -> DeviceArray[BufferT, StreamT]:
        """Check that this manager allocated an array: its buffer is then one of ours.

        :param array: device array of any backend.
        :return: the same array.
        :raises UnigpuError: if another manager allocated it.
        """
        if array.driver is not self:
            raise UnigpuError(f"this array was allocated on {array.driver.device.key}, not on "
                              f"{self.device.key}")
        return cast("DeviceArray[BufferT, StreamT]", array)

    def device_array(self, shape: Any, dtype: Any = np.float64) -> DeviceArray[BufferT, StreamT]:
        """Allocate an uninitialized array (``cuda.device_array``).

        :param shape: an integer or a tuple of integers.
        :param dtype: any NumPy type.
        :return: the array, in C order.
        """
        layout = CLayout.create(shape, dtype)
        buffer = self.allocate(max(layout.nbytes, MIN_ALLOCATION))
        return ContiguousDeviceArray(self, buffer, layout)

    def to_device(self, ary: Any, stream: Any = 0) -> DeviceArray[BufferT, StreamT]:
        """Allocate an array and copy host data into it (``cuda.to_device``).

        :param ary: NumPy array, or anything that NumPy converts to an array.
        :param stream: stream on which to copy (0: default stream).
        :return: the array, with the same shape and type.
        """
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
        """Create a stream.

        :return: a stream independent from the default one.
        """

    @abstractmethod
    def create_event(self, timing: bool = True) -> EventT:
        """Create an event.

        :param timing: is the event used to measure durations?
        :return: the event, not recorded yet.
        """

    def synchronize(self) -> None:
        """Wait until every command of the device has completed."""
        self.default_stream.synchronize()


class KernelExecutor(ABC):
    """Kernel launch and inspection."""

    @abstractmethod
    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        """Launch ``kernel`` (arguments already transferred: DeviceArray or scalars).

        :param kernel: kernel to run.
        :param config: grid, block, stream and shared memory of the launch.
        :param args: arguments of the kernel.
        """

    @abstractmethod
    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Generate the code of a kernel without running it.

        :param kernel: kernel to inspect.
        :param args: arguments that decide the types.
        :return: OpenCL C, Metal, PTX, Python source...
        """


class Driver(MemoryManager[BufferT, StreamT], StreamManager[StreamT, EventT], KernelExecutor):
    """Complete driver of a device.

    :param device: device of the driver.
    """

    def __init__(self, device: Device[Any]):
        """Keep the device; each backend then opens its own context."""
        self._device = device

    @property
    def device(self) -> Device[Any]:
        """Device given to the constructor."""
        return self._device

    def resolve_stream(self, stream: Any) -> StreamT:
        """Accept ``0``, ``None`` and the streams that this driver created."""
        if stream is None or (isinstance(stream, int) and stream == 0):
            return self.default_stream
        if not isinstance(stream, Stream) or stream.driver is not self:
            raise UnigpuError("this stream does not belong to device "
                              f"{self.device.key} (create it with unigpu.stream())")
        return cast(StreamT, stream)  # created by this driver: one of its streams

    def __repr__(self) -> str:
        """Show the class of the driver and the identifier of its device.

        :return: text between angle brackets.
        """
        return f"<{type(self).__name__} {self.device.key}>"

