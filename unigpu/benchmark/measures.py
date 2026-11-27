"""Measurement of a case: kernel (events), transfers and NumPy, for each size and device."""

from __future__ import annotations

import statistics
import time
import warnings
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from .. import api
from ..core.device import Device
from .cases import CaseTiming, Experiment, Measurement


class BenchmarkWarning(UserWarning):
    """A device could not run a benchmark (the others go on)."""


def run(case: Experiment, sizes: Optional[Sequence[int]] = None, *, device: Optional[Device] = None,
        limit: Optional[int] = None, repeats: int = 3,
        budget_ms: float = 1000.0) -> List[Measurement]:
    """Measure ``case`` for each size, on ``device`` (the current device by default).

    :param sizes: sizes to measure (by default, those of the case for this device).
    :param limit: keep only the first ``limit`` default sizes.
    :param repeats: number of measurements whose median is kept...
    :param budget_ms: ... as long as their total duration stays under this budget.
    """
    device = device or api.get_current_device()
    chosen = case.sizes_for(device, limit) if sizes is None else list(sizes)
    with api.device_scope(device):
        return [_measure(case, size, device, repeats, budget_ms) for size in chosen]


def compare(case: Experiment, devices: Optional[Sequence[Device]] = None, *,
            limit: Optional[int] = None, repeats: int = 3,
            budget_ms: float = 1000.0) -> List[Measurement]:
    """Measure ``case`` on each device (every detected one by default).

    Each device gets the sizes that suit it. A device that fails is reported
    with a :class:`BenchmarkWarning`; the others go on.
    """
    measurements: List[Measurement] = []
    for device in api.list_devices() if devices is None else devices:
        try:
            measurements += run(case, device=device, limit=limit, repeats=repeats,
                                budget_ms=budget_ms)
        except Exception as error:
            warnings.warn(f"{case.name} on {device.name}: {type(error).__name__}: {error}",
                          BenchmarkWarning, stacklevel=2)
    return measurements


def _measure(case: Experiment, size: int, device: Device, repeats: int,
             budget_ms: float) -> Measurement:
    host = list(case.arrays(size))
    arrays = _upload(host)
    case.launch(*arrays)                       # first launch: compilation, not measured
    api.synchronize()
    kernel_ms = _median_ms(lambda: _kernel_ms(case, arrays), repeats, budget_ms)
    # fresh data for the check: kernels that work in place or that
    # accumulate (histogram) have modified their arrays during the measurements
    arrays, upload_ms = _timed(lambda: _upload(host))
    case.launch(*arrays)
    api.synchronize()
    result, download_ms = _timed(lambda: case.fetch(*arrays))
    expected, numpy_ms = _timed_median(lambda: case.reference(*host), repeats, budget_ms)
    return CaseTiming(
        case=case.name, device=device.name, size=size, label=case.size_label(size),
        kernel_ms=kernel_ms, transfer_ms=upload_ms + download_ms, numpy_ms=numpy_ms,
        correct=bool(case.check(result, expected)),
        bytes_moved=case.bytes_moved(size) if case.bytes_moved else None,
        flops=case.flops(size) if case.flops else None, size_name=case.size_name)


def _upload(host: Sequence[np.ndarray]) -> list:
    arrays = [api.to_device(array) for array in host]
    api.synchronize()
    return arrays


def _kernel_ms(case: Experiment, arrays: Sequence[Any]) -> float:
    """Duration of the launches, measured with device events.

    The events of numba-cuda's simulator do not time (they return -1);
    everything is synchronous there, so the duration seen by the host is fine.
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
    begin = time.perf_counter()
    result = function()
    return result, (time.perf_counter() - begin) * 1e3


def _median_ms(measure: Callable[[], float], repeats: int, budget_ms: float) -> float:
    """Median of at most ``repeats`` measurements, stopping beyond ``budget_ms``."""
    durations = [measure()]
    while len(durations) < repeats and sum(durations) < budget_ms:
        durations.append(measure())
    return statistics.median(durations)


def _timed_median(function: Callable[[], Any], repeats: int,
                  budget_ms: float) -> Tuple[Any, float]:
    results = []

    def measure() -> float:
        result, milliseconds = _timed(function)
        results.append(result)
        return milliseconds

    milliseconds = _median_ms(measure, repeats, budget_ms)
    return results[0], milliseconds
