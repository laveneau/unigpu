"""Simulator driver: memory = NumPy arrays, execution = Python."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

import numpy as np

from ...core.driver import Driver, KernelSpec
from ...core.launch import LaunchConfig
from ...core.memory import Buffer, DeviceArray
from ...core.streams import Event, HostTimestampEvent, Stream
from .checked import checked
from .executor import GridExecutor


class SimBuffer(Buffer):
    """Buffer in host memory."""

    def __init__(self, nbytes: int):
        super().__init__(nbytes)
        self.data = np.zeros(nbytes, np.uint8)

    def write(self, data: np.ndarray, stream: Stream) -> None:
        self.data[:data.size] = data

    def read(self, out: np.ndarray, stream: Stream) -> None:
        out[:] = self.data[:out.size]

    def copy_from(self, other: Buffer, stream: Stream) -> None:
        self.data[:other.nbytes] = other.data[:other.nbytes]


class SimStream(Stream):
    """Simulator stream: every command is synchronous."""

    def synchronize(self) -> None:
        """Nothing to wait for: commands are executed immediately."""


class SimDriver(Driver):
    """Simulator driver."""

    def __init__(self, device):
        super().__init__(device)
        self._default_stream = SimStream(self)
        self._executor = GridExecutor()

    def allocate(self, nbytes: int) -> Buffer:
        return SimBuffer(nbytes)

    @property
    def default_stream(self) -> Stream:
        return self._default_stream

    def create_stream(self) -> Stream:
        return SimStream(self)

    def create_event(self, timing: bool = True) -> Event:
        return HostTimestampEvent(self, timing)

    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        self._executor.run(kernel.py_func, config, [self._kernel_value(a) for a in args])

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        return inspect.getsource(kernel.py_func)

    @staticmethod
    def _kernel_value(arg: Any) -> Any:
        if isinstance(arg, DeviceArray):
            typed = arg.buffer.data[:arg.nbytes].view(arg.dtype).reshape(arg.shape)
            return checked(typed)
        return arg
