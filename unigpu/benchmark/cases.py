"""What a benchmark measures: a case, and its measurements for one size on one device."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..core.device import Device, DeviceType


def fetch_last(*arrays: Any) -> np.ndarray:
    """Default result: the last array, copied to the host."""
    return arrays[-1].copy_to_host()


def close_enough(result: Any, expected: Any) -> bool:
    """Default check: equality up to ``float32`` rounding errors."""
    return bool(np.allclose(result, expected, rtol=1e-4, atol=1e-5))


def format_count(size: int) -> str:
    """Readable size: ``1,048,576``."""
    return f"{size:,}"


class Experiment(ABC):
    """An experiment to measure (its attributes are described with :class:`Case`)."""

    name: str
    arrays: Callable[[int], Sequence[np.ndarray]]
    launch: Callable[..., None]
    reference: Callable[..., Any]
    sizes: Sequence[int]
    simulator_sizes: Sequence[int]
    fetch: Callable[..., Any]
    check: Callable[[Any, Any], bool]
    size_label: Callable[[int], str]
    size_name: str
    bytes_moved: Optional[Callable[[int], float]]
    flops: Optional[Callable[[int], float]]

    @abstractmethod
    def sizes_for(self, device: Device, limit: Optional[int] = None) -> List[int]:
        """Sizes suited to ``device`` (the first ``limit`` ones, if given)."""


@dataclass(frozen=True)
class Case(Experiment):
    """An experiment to measure.

    :param name: displayed name.
    :param arrays: ``arrays(size)``: host arrays sent to the device (inputs,
        and initialized outputs), in the order of the arguments of ``launch``.
    :param launch: ``launch(*device_arrays)``: launches the kernel(s).
    :param reference: ``reference(*host_arrays)``: the expected result, with
        NumPy; must not modify its arguments.
    :param sizes: sizes measured on a real device.
    :param simulator_sizes: sizes measured on the simulator, which is very slow.
    :param fetch: ``fetch(*device_arrays)``: the result, on the host.
    :param check: ``check(result, expected)``: true if the result is right.
    :param size_label: how a size is written in the table ("512×512"...).
    :param size_name: what the size counts (title of the x axis).
    :param bytes_moved: bytes read and written by the kernel for a size (throughput).
    :param flops: floating-point operations for a size (GFLOP/s).
    """

    name: str
    arrays: Callable[[int], Sequence[np.ndarray]]
    launch: Callable[..., None]
    reference: Callable[..., Any]
    sizes: Sequence[int]
    simulator_sizes: Sequence[int]
    fetch: Callable[..., Any] = fetch_last
    check: Callable[[Any, Any], bool] = close_enough
    size_label: Callable[[int], str] = format_count
    size_name: str = "number of elements"
    bytes_moved: Optional[Callable[[int], float]] = None
    flops: Optional[Callable[[int], float]] = None

    def sizes_for(self, device: Device, limit: Optional[int] = None) -> List[int]:
        sizes = self.simulator_sizes if device.device_type == DeviceType.SIMULATOR else self.sizes
        return list(sizes)[:limit]


class Measurement(ABC):
    """Measurements of a case, for one size, on one device (durations in ms)."""

    case: str
    device: str
    size: int
    label: str
    kernel_ms: float
    transfer_ms: float
    numpy_ms: float
    correct: bool
    bytes_moved: Optional[float]
    flops: Optional[float]
    size_name: str

    @property
    @abstractmethod
    def total_ms(self) -> float:
        """Kernel and transfers."""

    @property
    @abstractmethod
    def speedup(self) -> float:
        """Speedup of the kernel over NumPy (above 1: the device wins)."""

    @property
    @abstractmethod
    def speedup_with_transfers(self) -> float:
        """Speedup when the transfers are counted too."""

    @property
    @abstractmethod
    def rate(self) -> Optional[Tuple[float, str]]:
        """Throughput of the kernel: ``(value, "GB/s")``, ``(value, "GFLOP/s")`` or ``None``."""


@dataclass(frozen=True)
class CaseTiming(Measurement):
    """Timings of a case, measured by :func:`run`."""

    case: str
    device: str
    size: int
    label: str
    kernel_ms: float
    transfer_ms: float
    numpy_ms: float
    correct: bool
    bytes_moved: Optional[float] = None
    flops: Optional[float] = None
    size_name: str = "size"

    @property
    def total_ms(self) -> float:
        return self.kernel_ms + self.transfer_ms

    @property
    def speedup(self) -> float:
        return self.numpy_ms / positive(self.kernel_ms)

    @property
    def speedup_with_transfers(self) -> float:
        return self.numpy_ms / positive(self.total_ms)

    @property
    def rate(self) -> Optional[Tuple[float, str]]:
        if self.flops is not None:
            return self.flops / positive(self.kernel_ms) / 1e6, "GFLOP/s"
        if self.bytes_moved is not None:
            return self.bytes_moved / positive(self.kernel_ms) / 1e6, "GB/s"
        return None


def positive(milliseconds: float) -> float:
    return max(milliseconds, 1e-6)


def grouped(items: Sequence[Measurement], key: Callable[[Measurement], Any]) -> list:
    """Group ``items`` by key, in order of first appearance."""
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return list(groups.items())
