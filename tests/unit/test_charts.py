"""Measurements shown as a chart (unit: matplotlib, the measurements, their grouping and the
writing of the sizes are mocked; the figure and its axes are plain mocks, matplotlib declaring
no interface for them)."""

import sys
import types
from unittest.mock import MagicMock, Mock, call

import pytest

from unigpu.benchmark import charts
from unigpu.benchmark.cases import Measurement

from .mocks import mock_of, patched


@pytest.fixture(autouse=True)
def grouped(monkeypatch):
    """The grouping of the measurements: one group per key, in order of appearance."""
    return patched(monkeypatch, charts, "grouped", side_effect=lambda rows, key: [
        (k, [r for r in rows if key(r) == k]) for k in dict.fromkeys(map(key, rows))])


@pytest.fixture(autouse=True)
def format_count(monkeypatch):
    return patched(monkeypatch, charts, "format_count", side_effect=lambda size: f"<{size}>")


def measurement(device="GPU", size=1 << 14, kernel_ms=1.0):
    return mock_of(Measurement, case="cas", device=device, size=size, kernel_ms=kernel_ms,
                   numpy_ms=4.0, total_ms=kernel_ms + 2, speedup=4.0 / kernel_ms,
                   speedup_with_transfers=4.0 / (kernel_ms + 2), size_name="elements")


def axes():
    chart = MagicMock()
    chart.spines = {side: Mock() for side in ("top", "right", "left", "bottom")}
    chart.get_legend_handles_labels.return_value = (["h1", "h2"], ["l1", "l2"])
    return chart


@pytest.fixture
def figure(monkeypatch):
    """The figure built by the fake ``matplotlib.figure`` module, with its two charts."""
    figure = MagicMock()
    figure.subplots.return_value = (axes(), axes())
    module = types.ModuleType("matplotlib.figure")
    module.Figure = Mock(return_value=figure)
    monkeypatch.setitem(sys.modules, "matplotlib.figure", module)
    return figure


def curves(chart):
    """Name and points of each line of ``chart``."""
    return [(c.kwargs["label"], list(zip(*c.args))) for c in chart.plot.call_args_list]


def charts_of(figure):
    return figure.subplots.return_value


def test_there_must_be_measurements():
    with pytest.raises(ValueError, match="no measurement to plot"):
        charts.plot([])


def test_the_figure_has_two_charts_side_by_side(figure):
    assert charts.plot([measurement()]) is figure
    sys.modules["matplotlib.figure"].Figure.assert_called_once_with(
        figsize=(10.5, 3.9), facecolor=charts.SURFACE, layout="constrained")
    figure.subplots.assert_called_once_with(1, 2)


def test_one_device_shows_the_kernel_with_and_without_transfers(figure):
    charts.plot([measurement(size=1 << 16, kernel_ms=2.0), measurement(size=1 << 14)])
    durations, speedups = charts_of(figure)
    assert curves(durations) == [("kernel", [(1 << 14, 1.0), (1 << 16, 2.0)]),
                                 ("kernel and transfers", [(1 << 14, 3.0), (1 << 16, 4.0)]),
                                 ("NumPy (CPU)", [(1 << 14, 4.0), (1 << 16, 4.0)])]
    assert curves(speedups) == [("kernel", [(1 << 14, 4.0), (1 << 16, 2.0)]),
                                ("kernel and transfers", [(1 << 14, 4 / 3), (1 << 16, 1.0)])]


def test_several_devices_show_the_kernel_on_each(figure, grouped):
    rows = [measurement(), measurement("Simulator", 8, 8.0)]
    charts.plot(rows)
    assert grouped.call_args.args[0] == rows and grouped.call_args.args[1](rows[1]) == "Simulator"
    durations, speedups = charts_of(figure)
    assert curves(durations) == [("GPU", [(1 << 14, 1.0)]), ("Simulator", [(8, 8.0)]),
                                 ("NumPy (CPU)", [(8, 4.0), (1 << 14, 4.0)])]
    assert curves(speedups) == [("GPU", [(1 << 14, 4.0)]), ("Simulator", [(8, 0.5)])]


def test_the_curves_take_the_colors_and_markers_of_the_series_in_turn(figure):
    charts.plot([measurement(f"device {n}") for n in range(8)])
    durations, _ = charts_of(figure)
    styles = [(c.kwargs["color"], c.kwargs["marker"]) for c in durations.plot.call_args_list]
    assert styles == [*zip(charts.SERIES_COLORS, charts.SERIES_MARKERS),
                      (charts.SERIES_COLORS[0], charts.SERIES_MARKERS[0])]


def test_the_speedups_mark_the_speed_of_numpy(figure):
    charts.plot([measurement()])
    _, speedups = charts_of(figure)
    speedups.axhline.assert_called_once_with(1, color=charts.INK_MUTED, linewidth=0.8, zorder=1)
    assert speedups.annotate.call_args.args == ("as fast as NumPy", (0, 1))


def test_both_charts_share_one_legend_below_the_figure(figure):
    charts.plot([measurement()])
    figure.legend.assert_called_once_with(
        ["h1", "h2"], ["l1", "l2"], loc="outside lower center", frameon=False, fontsize=8,
        labelcolor=charts.INK_SECONDARY, ncol=2)


def test_an_old_matplotlib_puts_the_legend_in_the_chart_of_durations(figure):
    figure.legend.side_effect = ValueError("'outside lower center' is not a valid value")
    charts.plot([measurement()])
    durations, _ = charts_of(figure)
    assert durations.legend.call_args.args == (["h1", "h2"], ["l1", "l2"])


@pytest.mark.parametrize("devices, title, text", [
    (["GPU"], None, "cas — GPU"), (["GPU", "Simulator"], None, "cas"), (["GPU"], "T", "T"),
])
def test_the_title_names_the_case_and_its_only_device(figure, devices, title, text):
    charts.plot([measurement(device) for device in devices], title)
    figure.suptitle.assert_called_once_with(text, color=charts.INK_PRIMARY, fontsize=11,
                                            x=0.01, ha="left")


def test_both_axes_are_logarithmic_with_a_grid_line_per_size(figure):
    charts.plot([measurement(size=1 << 16), measurement(size=1 << 14)])
    for chart, ylabel in zip(charts_of(figure), charts.Y_LABELS):
        assert chart.set_xscale.call_args == call("log", base=2)
        chart.set_yscale.assert_called_once_with("log")
        chart.set_xticks.assert_called_once_with([1 << 14, 1 << 16], ["$2^{14}$", "$2^{16}$"])
        chart.grid.assert_called_once_with(True, which="major", color=charts.GRID,
                                           linewidth=0.8, linestyle="-")
        chart.set_xlabel.assert_called_once_with("elements", color=charts.INK_SECONDARY,
                                                 fontsize=9)
        assert chart.set_ylabel.call_args.args == (ylabel,)


@pytest.mark.parametrize("sizes", [(8, 16), (1000, 1 << 14)])
def test_small_or_other_sizes_are_written_out(figure, sizes):
    charts.plot([measurement(size=size) for size in sizes])
    durations, _ = charts_of(figure)
    labels = [f"<{size}>" for size in sizes]
    durations.set_xticks.assert_called_once_with(list(sizes), labels)


def test_only_the_left_and_bottom_axes_are_drawn(figure):
    charts.plot([measurement()])
    for chart in charts_of(figure):
        chart.set_facecolor.assert_called_once_with(charts.SURFACE)
        for side in ("top", "right"):
            chart.spines[side].set_visible.assert_called_once_with(False)
        for side in ("left", "bottom"):
            chart.spines[side].set_color.assert_called_once_with(charts.AXIS)
        chart.tick_params.assert_called_once_with(colors=charts.INK_MUTED, labelsize=8)
