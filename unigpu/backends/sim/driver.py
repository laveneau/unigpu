"""Simulator driver: memory = NumPy arrays, execution = Python."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ...core.driver import Driver, KernelSpec
from ...core.launch import LaunchConfig
from ...core.memory import Buffer, DeviceArray
from ...core.streams import HostTimestampEvent, Stream
from .checked import checked
from .executor import GridRunner

if TYPE_CHECKING:  # pragma: no cover
    from ...core.device import Device


class SimStream(Stream["SimDriver"]):
    """Simulator stream: every command is synchronous."""

    def synchronize(self) -> None:
        """Nothing to wait for: commands are executed immediately."""


class SimBuffer(Buffer[SimStream]):
    """Buffer in host memory."""

    #: the bytes of the buffer.
    data: np.ndarray

    def __init__(self, nbytes: int):
        super().__init__(nbytes)
        self.data = np.zeros(nbytes, np.uint8)

    def write(self, data: np.ndarray, stream: SimStream) -> None:
        self.data[:data.size] = data

    def read(self, out: np.ndarray, stream: SimStream) -> None:
        out[:] = self.data[:out.size]

    def copy_from(self, other: SimBuffer, stream: SimStream) -> None:
        self.data[:other.nbytes] = other.data[:other.nbytes]


#: The simulator gives no GPU timestamp: the host timestamps the events.
SimEvent = HostTimestampEvent["SimDriver", SimStream]


class SimDriver(Driver[SimBuffer, SimStream, SimEvent]):
    """Simulator driver.

    :param runner: runs the kernels in Python.
    """

    def __init__(self, device: Device[Any], runner: GridRunner):
        super().__init__(device)
        self._default_stream = SimStream(self)
        self._runner = runner

    def allocate(self, nbytes: int) -> SimBuffer:
        return SimBuffer(nbytes)

    @property
    def default_stream(self) -> SimStream:
        return self._default_stream

    def create_stream(self) -> SimStream:
        return SimStream(self)

    def create_event(self, timing: bool = True) -> SimEvent:
        return SimEvent(self, timing)

    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        self.resolve_stream(config.stream)  # refuses the streams of the other drivers
        self._runner.run(kernel.py_func, config, [self._kernel_value(a) for a in args])

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        return inspect.getsource(kernel.py_func)

    def _kernel_value(self, arg: Any) -> Any:
        if isinstance(arg, DeviceArray):
            buffer = self.own(arg).buffer
            typed = buffer.data[:arg.nbytes].view(arg.dtype).reshape(arg.shape)
            return checked(typed)
        return arg
