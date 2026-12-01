"""Measurements shown as a table, and their summary."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from .cases import Measurement, grouped, positive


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
    """Write a duration, with more decimals if it is short.

    :param value: duration in milliseconds.
    :return: the number, without its unit.
    """
    decimals = 0 if value >= 100 else 1 if value >= 10 else 2 if value >= 1 else 3
    return f"{value:.{decimals}f}"


def _factor(value: float) -> str:
    """Write a speedup.

    :param value: the speedup, below 1 if NumPy is faster.
    :return: for example ``×12.3``.
    """
    if value >= 1:
        return f"×{value:.{0 if value >= 100 else 1}f}"
    return f"×{value:.2g}" if value >= 1e-4 else "<×0.0001"  # simulator: very slow


def _rate(rate: Optional[Tuple[float, str]]) -> str:
    """Write the rate of a kernel.

    :param rate: value and unit, ``None`` if the rate is unknown.
    :return: for example ``35 GB/s``, or a dash.
    """
    if rate is None:
        return "—"
    value, unit = rate
    if value < 1:
        return f"{value:.2g} {unit}" if value >= 1e-3 else f"<0.001 {unit}"
    return f"{value:.{0 if value >= 10 else 1}f} {unit}"


def format_table(measurements: Sequence[Measurement]) -> str:
    """Show measurements as a table: one block per case and per device.

    :param measurements: the measurements.
    :return: the text of the table, in columns of fixed width.
    """
    blocks = []
    for (case, device), rows in grouped(measurements, lambda m: (m.case, m.device)):
        cells = [[title for title, _ in _COLUMNS]]
        cells += [[value(m) for _, value in _COLUMNS] for m in rows]
        widths = [max(len(row[i]) for row in cells) for i in range(len(_COLUMNS))]
        lines = ["  ".join(cell.rjust(width) for cell, width in zip(row, widths))
                 for row in cells]
        blocks.append("\n".join([f"{case} — {device}", *lines]))
    return "\n\n".join(blocks)


def summarize(measurements: Sequence[Measurement]) -> str:
    """Say what to remember from the measurements, in one sentence per device.

    :param measurements: measurements of one case.
    :return: one line per device.
    """
    return "\n".join(_summary(device, rows)
                     for device, rows in grouped(measurements, lambda m: m.device))


def _summary(device: str, group: Sequence[Measurement]) -> str:
    """Say what to remember from the measurements of a device.

    :param device: name of the device.
    :param group: its measurements.
    :return: the sentence, which also gives the sizes whose result is wrong.
    """
    rows = sorted(group, key=lambda m: m.size)
    best = max(rows, key=lambda m: m.speedup)
    parts = [f"{device}: maximum kernel speedup {_factor(best.speedup)} (size {best.label})",
             *_thresholds(rows), _transfer_share(rows[-1])]
    wrong = [m.label for m in rows if not m.correct]
    if wrong:
        parts.append("WRONG RESULT for " + ", ".join(wrong))
    return "; ".join(parts) + "."


def _thresholds(rows: Sequence[Measurement]) -> List[str]:
    """Find from which size the kernel beats NumPy, alone and with its transfers.

    :param rows: measurements of a device, sorted by size.
    :return: both parts of the sentence.
    """
    kernel = next((m for m in rows if m.speedup >= 1), None)
    total = next((m for m in rows if m.speedup_with_transfers >= 1), None)
    return [f"the kernel beats NumPy from size {kernel.label}" if kernel
            else "the kernel never beats NumPy here",
            f"transfers included, from {total.label}" if total else "transfers included, never"]


def _transfer_share(largest: Measurement) -> str:
    """Compute the part of the time that the transfers take.

    :param largest: measurement of the largest size.
    :return: part of the sentence.
    """
    return (f"transfers take {largest.transfer_ms / positive(largest.total_ms):.0%}"
            f" of the time for {largest.label}")
