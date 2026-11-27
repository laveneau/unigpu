"""Measurements shown as a chart (with matplotlib)."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple
from .cases import Measurement, format_count, grouped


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
    devices = grouped(measurements, lambda m: m.device)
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
