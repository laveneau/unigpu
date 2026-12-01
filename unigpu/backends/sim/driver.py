"""Simulator driver: memory = NumPy arrays, execution = Python."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ...core.driver import Driver, KernelSpec
from ...core.launch import LaunchConfig
from ...core.memory import Buffer, DeviceArray
from ...core.streams import HostTimestampEvent, Stream
from .executor import GridRunner

if TYPE_CHECKING:  # pragma: no cover
    from ...core.device import Device


class SimStream(Stream["SimDriver"]):
    """Simulator stream: every command is synchronous."""

    def synchronize(self) -> None:
        """Nothing to wait for: commands are executed immediately."""


class SimBuffer(Buffer[SimStream]):
    """Buffer in host memory.

    :param nbytes: size in bytes.
    """

    #: the bytes of the buffer.
    data: np.ndarray

    def __init__(self, nbytes: int):
        """Allocate the bytes, filled with zeros."""
        super().__init__(nbytes)
        self.data = np.zeros(nbytes, np.uint8)

    def write(self, data: np.ndarray, stream: SimStream) -> None:
        """Copy the bytes immediately."""
        self.data[:data.size] = data

    def read(self, out: np.ndarray, stream: SimStream) -> None:
        """Copy the bytes immediately."""
        out[:] = self.data[:out.size]

    def copy_from(self, other: SimBuffer, stream: SimStream) -> None:
        """Copy the bytes immediately."""
        self.data[:other.nbytes] = other.data[:other.nbytes]


#: The simulator gives no GPU timestamp: the host timestamps the events.
SimEvent = HostTimestampEvent["SimDriver", SimStream]


class SimDriver(Driver[SimBuffer, SimStream, SimEvent]):
    """Simulator driver.

    :param device: device of the driver.
    :param runner: runs the kernels in Python.
    """

    def __init__(self, device: Device[Any], runner: GridRunner):
        """Create the default stream."""
        super().__init__(device)
        self._default_stream = SimStream(self)
        self._runner = runner

    def allocate(self, nbytes: int) -> SimBuffer:
        """Allocate host memory."""
        return SimBuffer(nbytes)

    @property
    def default_stream(self) -> SimStream:
        """Stream created with the driver."""
        return self._default_stream

    def create_stream(self) -> SimStream:
        """Create a stream that changes nothing: every command is synchronous."""
        return SimStream(self)

    def create_event(self, timing: bool = True) -> SimEvent:
        """Create an event timestamped by the host."""
        return SimEvent(self, timing)

    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        """Run the kernel on NumPy views of the buffers; it has ended when this method returns."""
        self.resolve_stream(config.stream)  # refuses the streams of the other drivers
        self._runner.run(kernel.py_func, config, [self._kernel_value(a) for a in args])

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Give the Python source, whatever the types of the arguments."""
        return inspect.getsource(kernel.py_func)

    def _kernel_value(self, arg: Any) -> Any:
        """Convert an argument for the kernel.

        :param arg: device array or scalar.
        :return: NumPy view of the buffer of the array (same data, no copy), or the scalar.
        """
        if isinstance(arg, DeviceArray):
            buffer = self.own(arg).buffer
            return buffer.data[:arg.nbytes].view(arg.dtype).reshape(arg.shape)
        return arg
