"""Measurement of a case: kernel (events), transfers and NumPy, for each size and device."""

from __future__ import annotations

import statistics
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import api
from ..core.device import Device
from .cases import CaseTiming, Experiment, Measurement


class BenchmarkWarning(UserWarning):
    """A device could not run a benchmark (the others go on)."""


class Sampling(ABC):
    """Which sizes of a case to measure, and how many times."""

    sizes: Optional[Sequence[int]]
    limit: Optional[int]
    repeats: int
    budget_ms: float

    @abstractmethod
    def sizes_for(self, case: Experiment, device: Device) -> List[int]:
        """Choose the sizes to measure.

        :param case: the experiment.
        :param device: device to measure.
        :return: the sizes.
        """


@dataclass(frozen=True)
class Plan(Sampling):
    """Plan of the measurements of a case.

    :param sizes: sizes to measure (by default, those of the case for each device).
    :param limit: keep only the first ``limit`` default sizes.
    :param repeats: number of measurements whose median is kept...
    :param budget_ms: ... as long as their total duration stays under this budget.
    """

    sizes: Optional[Sequence[int]] = None
    limit: Optional[int] = None
    repeats: int = 3
    budget_ms: float = 1000.0

    def sizes_for(self, case: Experiment, device: Device) -> List[int]:
        """Use the sizes of the plan for all the devices, or otherwise those of the case."""
        return case.sizes_for(device, self.limit) if self.sizes is None else list(self.sizes)


#: The sizes of the case for each device, three measurements within a second.
DEFAULT_PLAN = Plan()


def run(case: Experiment, device: Optional[Device] = None,
        plan: Sampling = DEFAULT_PLAN) -> List[Measurement]:
    """Measure a case for each size of a plan, on one device.

    :param case: the experiment.
    :param device: device to measure (the current one by default).
    :param plan: sizes and number of measurements.
    :return: measurements, one per size.
    """
    device = device or api.get_current_device()
    with api.device_scope(device):
        return [_measure(case, size, plan) for size in plan.sizes_for(case, device)]


def compare(case: Experiment, devices: Optional[Sequence[Device]] = None,
            plan: Sampling = DEFAULT_PLAN) -> List[Measurement]:
    """Measure a case on several devices.

    Each device gets the sizes that suit it. A device that fails is reported with a
    :class:`BenchmarkWarning`; the others go on.

    :param case: the experiment.
    :param devices: devices to measure (every detected one by default).
    :param plan: sizes and number of measurements.
    :return: measurements of the devices that did not fail, one after the other.
    """
    measurements: List[Measurement] = []
    for device in api.list_devices() if devices is None else devices:
        try:
            measurements += run(case, device, plan)
        except Exception as error:
            warnings.warn(f"{case.name} on {device.name}: {type(error).__name__}: {error}",
                          BenchmarkWarning, stacklevel=2)
    return measurements


def _measure(case: Experiment, size: int, plan: Sampling) -> Measurement:
    """Measure a case for one size, on the current device.

    The result is checked on fresh data: kernels that work in place or that accumulate
    (histogram) have modified their arrays during the measurements.

    :param case: the experiment.
    :param size: size of the data.
    :param plan: number of measurements.
    :return: the measurements.
    """
    host = list(case.arrays(size))
    kernel_ms = _kernel_median_ms(case, host, plan)
    arrays, upload_ms = _timed(lambda: _upload(host))
    result, download_ms = _launched_and_fetched(case, arrays)
    expected, numpy_ms = _timed_median(lambda: case.reference(*host), plan)
    return CaseTiming(
        case=case.name, device=api.get_current_device().name, size=size,
        label=case.size_label(size), kernel_ms=kernel_ms, transfer_ms=upload_ms + download_ms,
        numpy_ms=numpy_ms, correct=bool(case.check(result, expected)), **_volumes(case, size))


def _volumes(case: Experiment, size: int) -> Dict[str, Any]:
    """Compute what the rate of a kernel needs, and name the size.

    :param case: the experiment.
    :param size: size of the data.
    :return: bytes moved, operations (``None`` if unknown) and name of the size, as arguments of
    :class:`CaseTiming`.
    """
    return {"bytes_moved": case.bytes_moved(size) if case.bytes_moved else None,
            "flops": case.flops(size) if case.flops else None, "size_name": case.size_name}


def _kernel_median_ms(case: Experiment, host: Sequence[np.ndarray], plan: Sampling) -> float:
    """Measure the kernel, after a first launch that compiles it.

    :param case: the experiment.
    :param host: its arrays, sent to the device but left as they are on the host.
    :param plan: number of measurements.
    :return: median duration, in milliseconds.
    """
    arrays = _upload(host)
    case.launch(*arrays)                       # first launch: compilation, not measured
    api.synchronize()
    return _median_ms(lambda: _kernel_ms(case, arrays), plan)


def _launched_and_fetched(case: Experiment, arrays: Sequence[Any]) -> Tuple[Any, float]:
    """Launch the kernel once, then fetch its result.

    :param case: the experiment.
    :param arrays: its arrays, on the device.
    :return: the result, and how long it took to fetch it, in milliseconds.
    """
    case.launch(*arrays)
    api.synchronize()
    return _timed(lambda: case.fetch(*arrays))


def _upload(host: Sequence[np.ndarray]) -> list:
    """Send arrays to the device, and wait for the end of the transfers.

    :param host: arrays of the host.
    :return: arrays of the device.
    """
    arrays = [api.to_device(array) for array in host]
    api.synchronize()
    return arrays


def _kernel_ms(case: Experiment, arrays: Sequence[Any]) -> float:
    """Measure the launches of a case once, with device events.

    The events of numba-cuda's simulator do not time (they return -1); everything is synchronous
    there, so the duration seen by the host is fine.

    :param case: the experiment.
    :param arrays: its arrays, on the device.
    :return: duration in milliseconds.
    """
    start, end = api.event(), api.event()
    begin = time.perf_counter()
    start.record()
    case.launch(*arrays)
    end.record()
    end.synchronize()
    host_ms = (time.perf_counter() - begin) * 1e3
    elapsed = start.elapsed_time(end)
    return elapsed if elapsed >= 0 else host_ms


def _timed(function: Callable[[], Any]) -> Tuple[Any, float]:
    """Measure a function once, with the clock of the host.

    :param function: function to call.
    :return: its result, and its duration in milliseconds.
    """
    begin = time.perf_counter()
    result = function()
    return result, (time.perf_counter() - begin) * 1e3


def _median_ms(measure: Callable[[], float], plan: Sampling) -> float:
    """Repeat a measurement, at least once, until there are ``repeats`` of them or until they reach
    ``budget_ms``.

    :param measure: gives a duration in milliseconds.
    :param plan: number of measurements and budget.
    :return: median duration, in milliseconds.
    """
    durations = [measure()]
    while len(durations) < plan.repeats and sum(durations) < plan.budget_ms:
        durations.append(measure())
    return statistics.median(durations)


def _timed_median(function: Callable[[], Any], plan: Sampling) -> Tuple[Any, float]:
    """Measure a function several times, with the clock of the host.

    :param function: function to call.
    :param plan: number of measurements and budget.
    :return: its first result, and its median duration in milliseconds.
    """
    results = []

    def measure() -> float:
        """Call the function once, and keep its result.

        :return: its duration in milliseconds.
        """
        result, milliseconds = _timed(function)
        results.append(result)
        return milliseconds

    milliseconds = _median_ms(measure, plan)
    return results[0], milliseconds
