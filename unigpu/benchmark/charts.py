"""Measurements shown as a chart (with matplotlib)."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from .cases import Measurement, format_count, grouped

#: Points of a curve, (size, value), and a named curve.
Points = List[Tuple[int, float]]
Curve = Tuple[str, Points]


#: Colors (categorical palette validated for color blindness, in this order),
#: marker shapes (secondary encoding), inks and surfaces of the charts.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                 "#6250d6", "#e34948")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"

#: Labels of the vertical axes of the charts: durations, then speedups.
Y_LABELS = ("duration (ms)", "speedup over NumPy")


def plot(measurements: Sequence[Measurement], title: Optional[str] = None):
    """Chart of a case's measurements: durations (left) and speedup (right).

    With a single device: the kernel, the kernel with its transfers, and NumPy. With several: the
    kernel on each device, and NumPy. Both axes are logarithmic. The table of
    :func:`format_table` gives the values.

    :param measurements: measurements of one case.
    :param title: title of the figure (by default the case, with its device if there is only
        one).
    :return: the matplotlib figure (displayed by the notebook).
    :raises ValueError: if there is no measurement.
    :raises ImportError: if matplotlib is not installed.
    """
    if not measurements:
        raise ValueError("no measurement to plot (did the benchmark fail on this device?)")
    figure, durations, speedups = _figure()
    for axes, curves, ylabel in zip((durations, speedups), _series(measurements), Y_LABELS):
        _draw(axes, curves)
        _style(axes, ylabel, measurements)
    _mark_numpy(speedups)
    _legend(figure, durations)
    _set_title(figure, measurements, title)
    return figure


def _figure():
    """Create the figure, with its two charts side by side.

    :return: the figure, then the axes of the durations and those of the speedups.
    """
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 3.9), facecolor=SURFACE, layout="constrained")
    durations, speedups = figure.subplots(1, 2)
    return figure, durations, speedups


def _set_title(figure, measurements: Sequence[Measurement], title: Optional[str]) -> None:
    """Write the title of the figure.

    :param figure: the figure.
    :param measurements: measurements of one case.
    :param title: the title (by default the case, with its device if there is only one).
    """
    first = measurements[0]
    devices = sorted({m.device for m in measurements})
    text = title or (f"{first.case} — {devices[0]}" if len(devices) == 1 else first.case)
    figure.suptitle(text, color=INK_PRIMARY, fontsize=11, x=0.01, ha="left")


def _series(measurements: Sequence[Measurement]) -> Tuple[List[Curve], List[Curve]]:
    """Make the curves of both charts; those of NumPy are only in the first one.

    :param measurements: measurements of one case.
    :return: curves of the durations and of the speedups.
    """
    devices = grouped(measurements, lambda m: m.device)
    numpy_times = ("NumPy (CPU)", _points(sorted(measurements, key=lambda m: m.size),
                                          lambda m: m.numpy_ms))
    if len(devices) == 1:
        times, ratios = _series_of_one_device(devices[0][1])
    else:
        times = [(device, _points(rows, lambda m: m.kernel_ms)) for device, rows in devices]
        ratios = [(device, _points(rows, lambda m: m.speedup)) for device, rows in devices]
    return [*times, numpy_times], ratios


def _series_of_one_device(rows: Sequence[Measurement]) -> Tuple[List[Curve], List[Curve]]:
    """Make the curves of a device: the kernel alone, then with its transfers.

    :param rows: measurements of the device.
    :return: curves of the durations and of the speedups.
    """
    times = [("kernel", _points(rows, lambda m: m.kernel_ms)),
             ("kernel and transfers", _points(rows, lambda m: m.total_ms))]
    ratios = [("kernel", _points(rows, lambda m: m.speedup)),
              ("kernel and transfers", _points(rows, lambda m: m.speedup_with_transfers))]
    return times, ratios


def _points(rows: Sequence[Measurement], value: Callable[[Measurement], float]) -> Points:
    """Make the points of a curve.

    :param rows: measurements of one curve.
    :param value: gives the value of a measurement.
    :return: points sorted by size, the last one for each size.
    """
    unique = {m.size: value(m) for m in rows}
    return sorted(unique.items())


def _draw(axes, curves: Sequence[Curve]) -> None:
    """Draw one line per curve, with the colors and the markers of the series, in this order.

    :param axes: axes of the chart.
    :param curves: curves of the chart.
    """
    for slot, (name, points) in enumerate(curves):
        sizes, values = zip(*points)
        axes.plot(sizes, values, label=name, color=SERIES_COLORS[slot % len(SERIES_COLORS)],
                  linewidth=2, solid_capstyle="round", solid_joinstyle="round",
                  marker=SERIES_MARKERS[slot % len(SERIES_MARKERS)], markersize=6,
                  markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)


def _mark_numpy(speedups) -> None:
    """Draw the line of the speedups equal to 1.

    :param speedups: axes of the speedups.
    """
    speedups.axhline(1, color=INK_MUTED, linewidth=0.8, zorder=1)
    speedups.annotate("as fast as NumPy", (0, 1), xycoords=("axes fraction", "data"),
                      xytext=(4, 4), textcoords="offset points", color=INK_MUTED, fontsize=8)


def _legend(figure, axes) -> None:
    """Write one legend for both charts (same colors), below the figure.

    :param figure: the figure.
    :param axes: axes of the chart that has all the curves.
    """
    handles, labels = axes.get_legend_handles_labels()
    options = {"frameon": False, "fontsize": 8, "labelcolor": INK_SECONDARY,
               "ncol": min(len(labels), 4)}
    try:
        figure.legend(handles, labels, loc="outside lower center", **options)
    except ValueError:  # matplotlib < 3.7: legend inside the chart of durations
        axes.legend(handles, labels, **options)


def _style(axes, ylabel: str, measurements: Sequence[Measurement]) -> None:
    """Set the axes of a chart and their titles.

    :param axes: axes of the chart.
    :param ylabel: title of the vertical axis.
    :param measurements: measurements of the chart.
    """
    _scales(axes, sorted({m.size for m in measurements}))
    _frame(axes)
    axes.set_xlabel(measurements[0].size_name, color=INK_SECONDARY, fontsize=9)
    axes.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)


def _scales(axes, sizes: Sequence[int]) -> None:
    """Set logarithmic axes, with a tick and a grid line per size.

    :param axes: axes of the chart.
    :param sizes: all the sizes, sorted.
    """
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set_xticks(sizes, [_tick(size, sizes) for size in sizes])
    axes.minorticks_off()
    axes.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    axes.set_axisbelow(True)


def _frame(axes) -> None:
    """Color the surface, hide the top and right sides, and mute the ticks.

    :param axes: axes of the chart.
    """
    axes.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=INK_MUTED, labelsize=8)


def _tick(size: int, sizes: Sequence[int]) -> str:
    """Write the label of a size.

    :param size: the size.
    :param sizes: all the sizes.
    :return: a power of two (``2¹⁶``) if all the sizes are, and if one reaches 2¹⁴; the
        value otherwise.
    """
    powers = all(s & (s - 1) == 0 for s in sizes) and max(sizes) >= 1 << 14
    return f"$2^{{{size.bit_length() - 1}}}$" if powers else format_count(size)
