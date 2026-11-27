"""Benchmarks: duration of a computation by data size, on each device.

A :class:`Case` describes an experiment: the arrays of a given size, the
launch of the kernel(s), the retrieval of the result, and the same
computation written with NumPy. :func:`run` measures this case for a series
of sizes, on the current device, and checks each result. For each size:

* the duration of the **kernel** alone, measured with events (like
  ``cudaEventElapsedTime``), after a first launch that compiles it;
* the duration of the **transfers**: sending the arrays, then fetching the result;
* the duration of the same computation with **NumPy**, on the CPU;

hence the speedup, with or without the transfers, and the memory throughput
(GB/s) or the compute rate (GFLOP/s). :func:`format_table` shows the
measurements as a table, :func:`plot` as a chart (with matplotlib), and
:func:`compare` measures a case on several devices. ::

    from unigpu import benchmark
    results = benchmark.run(case, sizes=[2 ** k for k in range(10, 25, 2)])
    print(benchmark.format_table(results))
    benchmark.plot(results)
"""

from __future__ import annotations

import statistics
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import api
from .core.device import Device, DeviceType


class BenchmarkWarning(UserWarning):
    """A device could not run a benchmark (the others go on)."""


def fetch_last(*arrays: Any) -> np.ndarray:
    """Default result: the last array, copied to the host."""
    return arrays[-1].copy_to_host()


def close_enough(result: Any, expected: Any) -> bool:
    """Default check: equality up to ``float32`` rounding errors."""
    return bool(np.allclose(result, expected, rtol=1e-4, atol=1e-5))


def format_count(size: int) -> str:
    """Readable size: ``1,048,576``."""
    return f"{size:,}"


@dataclass(frozen=True)
class Case:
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
        """Sizes suited to ``device`` (the first ``limit`` ones, if given)."""
        sizes = self.simulator_sizes if device.device_type == DeviceType.SIMULATOR else self.sizes
        return list(sizes)[:limit]


@dataclass(frozen=True)
class Measurement:
    """Measurements of a case, for one size, on one device (durations in ms)."""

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
        """Kernel and transfers."""
        return self.kernel_ms + self.transfer_ms

    @property
    def speedup(self) -> float:
        """Speedup of the kernel over NumPy (above 1: the device wins)."""
        return self.numpy_ms / _positive(self.kernel_ms)

    @property
    def speedup_with_transfers(self) -> float:
        """Speedup when the transfers are counted too."""
        return self.numpy_ms / _positive(self.total_ms)

    @property
    def rate(self) -> Optional[Tuple[float, str]]:
        """Throughput of the kernel: ``(value, "GB/s")``, ``(value, "GFLOP/s")`` or ``None``."""
        if self.flops is not None:
            return self.flops / _positive(self.kernel_ms) / 1e6, "GFLOP/s"
        if self.bytes_moved is not None:
            return self.bytes_moved / _positive(self.kernel_ms) / 1e6, "GB/s"
        return None


def _positive(milliseconds: float) -> float:
    return max(milliseconds, 1e-6)


def run(case: Case, sizes: Optional[Sequence[int]] = None, *, device: Optional[Device] = None,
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


def compare(case: Case, devices: Optional[Sequence[Device]] = None, *,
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


def _measure(case: Case, size: int, device: Device, repeats: int,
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
    return Measurement(
        case=case.name, device=device.name, size=size, label=case.size_label(size),
        kernel_ms=kernel_ms, transfer_ms=upload_ms + download_ms, numpy_ms=numpy_ms,
        correct=bool(case.check(result, expected)),
        bytes_moved=case.bytes_moved(size) if case.bytes_moved else None,
        flops=case.flops(size) if case.flops else None, size_name=case.size_name)


def _upload(host: Sequence[np.ndarray]) -> list:
    arrays = [api.to_device(array) for array in host]
    api.synchronize()
    return arrays


def _kernel_ms(case: Case, arrays: Sequence[Any]) -> float:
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


# --- Presentation ------------------------------------------------------------------------

#: Table columns: (title, displayed value).
_COLUMNS: Sequence[Tuple[str, Callable[[Measurement], str]]] = (
    ("size", lambda m: m.label),
    ("kernel (ms)", lambda m: _milliseconds(m.kernel_ms)),
    ("transfers (ms)", lambda m: _milliseconds(m.transfer_ms)),
    ("NumPy (ms)", lambda m: _milliseconds(m.numpy_ms)),
    ("speedup", lambda m: _factor(m.speedup)),
    ("with transfers", lambda m: _factor(m.speedup_with_transfers)),
    ("throughput", lambda m: _rate(m.rate)),
    ("result", lambda m: "correct" if m.correct else "WRONG"),
)


def _milliseconds(value: float) -> str:
    decimals = 0 if value >= 100 else 1 if value >= 10 else 2 if value >= 1 else 3
    return f"{value:.{decimals}f}"


def _factor(value: float) -> str:
    if value >= 1:
        return f"×{value:.{0 if value >= 100 else 1}f}"
    return f"×{value:.2g}" if value >= 1e-4 else "<×0.0001"  # simulator: very slow


def _rate(rate: Optional[Tuple[float, str]]) -> str:
    if rate is None:
        return "—"
    value, unit = rate
    if value < 1:
        return f"{value:.2g} {unit}" if value >= 1e-3 else f"<0.001 {unit}"
    return f"{value:.{0 if value >= 10 else 1}f} {unit}"


def format_table(measurements: Sequence[Measurement]) -> str:
    """Table of measurements: one block per case and per device."""
    blocks = []
    for (case, device), rows in _groups(measurements, lambda m: (m.case, m.device)):
        cells = [[title for title, _ in _COLUMNS]]
        cells += [[value(m) for _, value in _COLUMNS] for m in rows]
        widths = [max(len(row[i]) for row in cells) for i in range(len(_COLUMNS))]
        lines = ["  ".join(cell.rjust(width) for cell, width in zip(row, widths))
                 for row in cells]
        blocks.append("\n".join([f"{case} — {device}", *lines]))
    return "\n\n".join(blocks)


def summarize(measurements: Sequence[Measurement]) -> str:
    """What to remember from the measurements, in one sentence per device."""
    sentences = []
    for device, group in _groups(measurements, lambda m: m.device):
        rows = sorted(group, key=lambda m: m.size)
        best = max(rows, key=lambda m: m.speedup)
        kernel = next((m for m in rows if m.speedup >= 1), None)
        total = next((m for m in rows if m.speedup_with_transfers >= 1), None)
        largest = rows[-1]
        parts = [f"{device}: maximum kernel speedup {_factor(best.speedup)} "
                 f"(size {best.label})",
                 f"the kernel beats NumPy from size {kernel.label}" if kernel
                 else "the kernel never beats NumPy here",
                 f"transfers included, from {total.label}" if total
                 else "transfers included, never",
                 f"transfers take {largest.transfer_ms / _positive(largest.total_ms):.0%}"
                 f" of the time for {largest.label}"]
        wrong = [m.label for m in rows if not m.correct]
        if wrong:
            parts.append("WRONG RESULT for " + ", ".join(wrong))
        sentences.append("; ".join(parts) + ".")
    return "\n".join(sentences)


def _groups(items: Sequence[Measurement], key: Callable[[Measurement], Any]) -> list:
    """Group ``items`` by key, in order of first appearance."""
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return list(groups.items())


#: Colors (categorical palette validated for color blindness, in this order),
#: marker shapes (secondary encoding), inks and surfaces of the charts.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                 "#6250d6", "#e34948")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"


def plot(measurements: Sequence[Measurement], title: Optional[str] = None):
    """Chart of a case's measurements: durations (left) and speedup (right).

    With a single device: the kernel, the kernel with its transfers, and NumPy.
    With several: the kernel on each device, and NumPy. Both axes are
    logarithmic. The table of :func:`format_table` gives the values.

    :returns: the matplotlib figure (displayed by the notebook).
    :raises ValueError: if there is no measurement.
    :raises ImportError: if matplotlib is not installed.
    """
    if not measurements:
        raise ValueError("no measurement to plot (did the benchmark fail on this device?)")
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 3.9), facecolor=SURFACE, layout="constrained")
    durations, speedups = figure.subplots(1, 2)
    times, ratios = _series(measurements)
    for slot, (name, points) in enumerate(times):
        _line(durations, slot, name, points)
    for slot, (name, points) in enumerate(ratios):
        _line(speedups, slot, name, points)
    speedups.axhline(1, color=INK_MUTED, linewidth=0.8, zorder=1)
    speedups.annotate("as fast as NumPy", (0, 1), xycoords=("axes fraction", "data"),
                      xytext=(4, 4), textcoords="offset points", color=INK_MUTED, fontsize=8)
    sizes = sorted({m.size for m in measurements})
    first = measurements[0]
    for axes, ylabel in ((durations, "duration (ms)"),
                         (speedups, "speedup over NumPy")):
        _style(axes, ylabel, first.size_name, sizes)
    _legend(figure, durations)
    devices = sorted({m.device for m in measurements})
    figure.suptitle(title or (f"{first.case} — {devices[0]}" if len(devices) == 1
                              else first.case),
                    color=INK_PRIMARY, fontsize=11, x=0.01, ha="left")
    return figure


def _series(measurements: Sequence[Measurement]):
    """Curves (name, [(size, value)...]) of the durations and of the speedups."""
    devices = _groups(measurements, lambda m: m.device)
    numpy_times = _points(sorted(measurements, key=lambda m: m.size), lambda m: m.numpy_ms)
    if len(devices) == 1:
        rows = devices[0][1]
        times = [("kernel", _points(rows, lambda m: m.kernel_ms)),
                 ("kernel and transfers", _points(rows, lambda m: m.total_ms)),
                 ("NumPy (CPU)", numpy_times)]
        ratios = [("kernel", _points(rows, lambda m: m.speedup)),
                  ("kernel and transfers", _points(rows, lambda m: m.speedup_with_transfers))]
        return times, ratios
    times = [(device, _points(rows, lambda m: m.kernel_ms)) for device, rows in devices]
    ratios = [(device, _points(rows, lambda m: m.speedup)) for device, rows in devices]
    return [*times, ("NumPy (CPU)", numpy_times)], ratios


def _points(rows: Sequence[Measurement], value: Callable[[Measurement], float]) -> list:
    unique = {m.size: value(m) for m in rows}
    return sorted(unique.items())


def _line(axes, slot: int, name: str, points: Sequence[Tuple[int, float]]) -> None:
    sizes, values = zip(*points)
    color = SERIES_COLORS[slot % len(SERIES_COLORS)]
    axes.plot(sizes, values, label=name, color=color, linewidth=2, solid_capstyle="round",
              solid_joinstyle="round", marker=SERIES_MARKERS[slot % len(SERIES_MARKERS)],
              markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)


def _legend(figure, axes) -> None:
    """One legend for both charts (same colors), below the figure."""
    handles, labels = axes.get_legend_handles_labels()
    options = {"frameon": False, "fontsize": 8, "labelcolor": INK_SECONDARY,
               "ncol": min(len(labels), 4)}
    try:
        figure.legend(handles, labels, loc="outside lower center", **options)
    except ValueError:  # matplotlib < 3.7: legend inside the chart of durations
        axes.legend(handles, labels, **options)


def _style(axes, ylabel: str, size_name: str, sizes: Sequence[int]) -> None:
    axes.set_facecolor(SURFACE)
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set_xticks(sizes, [_tick(size, sizes) for size in sizes])
    axes.minorticks_off()
    axes.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=INK_MUTED, labelsize=8)
    axes.set_xlabel(size_name, color=INK_SECONDARY, fontsize=9)
    axes.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)


def _tick(size: int, sizes: Sequence[int]) -> str:
    """Tick label: ``2¹⁶`` for large powers of two, otherwise the value."""
    powers = all(s & (s - 1) == 0 for s in sizes) and max(sizes) >= 1 << 14
    return f"$2^{{{size.bit_length() - 1}}}$" if powers else format_count(size)
