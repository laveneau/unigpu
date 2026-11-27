"""Preparation of a launch's arguments (automatic transfers)."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Sequence, Tuple

import numpy as np

from ..errors import LaunchError, UnigpuError, UnigpuPerformanceWarning
from .driver import MemoryManager
from .memory import DeviceArray
from .streams import Stream

#: Largest array dimension (dimensions are passed as int32).
MAX_EXTENT = 2 ** 31 - 1

_SCALARS = (bool, int, float, np.generic)


class PreparedArguments(ABC):
    """Arguments ready for the driver, and copies back to perform after the kernel."""

    values: List[Any]
    writebacks: List[Tuple[np.ndarray, DeviceArray]]

    @abstractmethod
    def finish(self, stream: Stream) -> None:
        """Copy the NumPy arrays passed directly to the kernel back to the host."""


@dataclass
class LaunchArguments(PreparedArguments):
    """Arguments of one launch, with the arrays to copy back."""

    values: List[Any]
    writebacks: List[Tuple[np.ndarray, DeviceArray]] = field(default_factory=list)

    def finish(self, stream: Stream) -> None:
        for host, device in self.writebacks:
            if host.flags.writeable:
                device.copy_to_host(host, stream)


def prepare_arguments(memory: MemoryManager, args: Sequence[Any],
                      stream: Stream) -> PreparedArguments:
    """Convert user arguments for the device of ``memory``.

    * a :class:`DeviceArray` is passed as is (it must belong to ``memory``);
    * a NumPy array is copied to the device, then copied back after the
      kernel (with a :class:`UnigpuPerformanceWarning`, as numba does);
    * a scalar is passed by value.

    :raises UnigpuError: for an argument of another type.
    :raises LaunchError: if an array dimension exceeds 2³¹ - 1.
    """
    prepared = LaunchArguments([])
    for position, arg in enumerate(args):
        if isinstance(arg, np.ndarray):
            device = _copied_to_device(memory, arg, stream)
            prepared.values.append(device)
            prepared.writebacks.append((arg, device))
        else:
            prepared.values.append(_passed_value(memory, arg, position))
    _check_extents(prepared.values)
    return prepared


def _copied_to_device(memory: MemoryManager, array: np.ndarray, stream: Stream) -> DeviceArray:
    """Copy of a NumPy array passed directly to the kernel, with a warning."""
    warnings.warn("NumPy array passed directly to the kernel: it is copied to the "
                  "device and back to the host at every launch",
                  UnigpuPerformanceWarning, stacklevel=4)
    return memory.to_device(array, stream)


def _passed_value(memory: MemoryManager, arg: Any, position: int) -> Any:
    """A device array of ``memory`` or a scalar, passed as is."""
    if isinstance(arg, DeviceArray):
        return memory.own(arg)
    if isinstance(arg, _SCALARS):
        return arg
    raise UnigpuError(f"argument {position} has an unsupported type: "
                      f"{type(arg).__name__} (expected a NumPy array, a device "
                      "array or a scalar)")


def _check_extents(values: List[Any]) -> None:
    """:raises LaunchError: if an array dimension exceeds 2³¹ - 1."""
    for value in values:
        if isinstance(value, DeviceArray) and any(e > MAX_EXTENT for e in value.shape):
            raise LaunchError(f"array dimension too large: {value.shape}")
