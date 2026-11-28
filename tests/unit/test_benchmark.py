"""Benchmarks: measurements, checks, table, summary and chart."""

from types import SimpleNamespace

import numpy as np
import pytest

from unigpu import benchmark
from unigpu.benchmark import Case, measures, tables
from unigpu.benchmark.cases import CaseTiming, Experiment, Measurement
from unigpu.core.device import Device, DeviceType

from .mocks import mock_of, realizes


def measurement(**changes):
    values = {"case": "cas", "device": "GPU", "size": 1024, "label": "1,024",
              "kernel_ms": 2.0, "transfer_ms": 6.0, "numpy_ms": 4.0, "correct": True}
    values.update(changes)
    return CaseTiming(**values)


def test_the_plan_realizes_the_sampling():
    assert realizes(measures.Plan, measures.Sampling)


def test_the_plan_gives_its_sizes_or_those_of_the_case():
    case, device = mock_of(Experiment), mock_of(Device)
    case.sizes_for.return_value = [1 << 20]
    assert measures.Plan(sizes=(8, 16)).sizes_for(case, device) == [8, 16]
    assert measures.Plan(limit=1).sizes_for(case, device) == [1 << 20]
    case.sizes_for.assert_called_once_with(device, 1)


def test_default_helpers():
    assert benchmark.format_count(1048576) == "1,048,576"
    assert benchmark.close_enough(np.float32([1, 2]), [1, 2.00001])
    assert not benchmark.close_enough(np.float32([1, 2]), [1, 3])
    assert benchmark.fetch_last(None, SimpleNamespace(copy_to_host=lambda: "host")) == "host"


def test_sizes_depend_on_the_device():
    case = Case(name="case", arrays=lambda n: (), launch=lambda: None, reference=lambda: None,
                sizes=[1 << 20, 1 << 22], simulator_sizes=[16, 32, 64])
    simulator = SimpleNamespace(device_type=DeviceType.SIMULATOR)
    gpu_device = SimpleNamespace(device_type=DeviceType.GPU)
    assert case.sizes_for(simulator) == [16, 32, 64]
    assert case.sizes_for(gpu_device, limit=1) == [1 << 20]


def test_measurement_derived_values():
    m = measurement(flops=4e9)
    assert m.total_ms == 8.0 and m.speedup == 2.0 and m.speedup_with_transfers == 0.5
    assert m.rate == (2000.0, "GFLOP/s")
    assert measurement(bytes_moved=12e6).rate == (6.0, "GB/s")
    assert measurement().rate is None
    assert measurement(kernel_ms=0.0).speedup == 4.0 / 1e-6   # timer too coarse


def test_repetitions_stop_at_the_budget():
    durations = iter([600.0, 700.0, 800.0, 900.0])
    plan = benchmark.Plan(repeats=5, budget_ms=1000)
    assert measures._median_ms(lambda: next(durations), plan) == 650.0
    assert measures._median_ms(lambda: 1.0, benchmark.Plan(repeats=3, budget_ms=1000)) == 1.0


def test_number_formats():
    assert [tables._milliseconds(v) for v in (123.4, 12.34, 1.234, 0.1234)] == \
        ["123", "12.3", "1.23", "0.123"]
    assert [tables._factor(v) for v in (123.4, 2.34, 0.0123, 0.00001)] == \
        ["×123", "×2.3", "×0.012", "<×0.0001"]
    assert tables._rate(None) == "—"
    assert [tables._rate((v, "GB/s")) for v in (0.00001, 0.0123, 2.34, 123.4)] == \
        ["<0.001 GB/s", "0.012 GB/s", "2.3 GB/s", "123 GB/s"]


def test_table_has_one_block_per_case_and_device():
    rows = [measurement(), measurement(size=2048, label="2 048", correct=False),
            measurement(device="Simulator", bytes_moved=12e3)]
    table = benchmark.format_table(rows)
    blocks = table.split("\n\n")
    assert len(blocks) == 2 and blocks[0].startswith("cas — GPU")
    header = blocks[0].splitlines()[1]
    assert "kernel (ms)" in header and "with transfers" in header and "result" in header
    assert "WRONG" in blocks[0] and "correct" in blocks[0] and "—" in blocks[0]
    assert "GB/s" in blocks[1]


def test_summary():
    rows = [measurement(size=1, label="1", kernel_ms=8, numpy_ms=1),
            measurement(size=2, label="2", kernel_ms=1, transfer_ms=1, numpy_ms=4),
            measurement(device="Simulator", kernel_ms=100, numpy_ms=1, correct=False)]
    gpu_line, simulator_line = benchmark.summarize(rows).splitlines()
    assert gpu_line.startswith("GPU: maximum kernel speedup ×4.0 (size 2)")
    assert "beats NumPy from size 2" in gpu_line
    assert "transfers included, from 2" in gpu_line and "50% of the time for 2" in gpu_line
    assert "never beats NumPy" in simulator_line and "transfers included, never" in \
        simulator_line
    assert "WRONG RESULT for 1,024" in simulator_line


class TestPlot:
    @pytest.fixture(autouse=True)
    def matplotlib(self):
        return pytest.importorskip("matplotlib")

    @staticmethod
    def rows(device="GPU", sizes=(1 << 14, 1 << 16)):
        return [measurement(device=device, size=s, label=str(s), kernel_ms=s / 1e4)
                for s in sizes]

    def test_one_device(self):
        figure = benchmark.plot(self.rows())
        durations, speedups = figure.axes
        labels = [t.get_text() for t in figure.legends[0].get_texts()]
        assert labels == ["kernel", "kernel and transfers", "NumPy (CPU)"]
        assert len(durations.lines) == 3 and len(speedups.lines) == 3   # + the "1" line
        assert figure.texts[0].get_text() == "cas — GPU"
        assert [t.get_text() for t in durations.get_xticklabels()] == ["$2^{14}$", "$2^{16}$"]
        assert durations.get_xscale() == "log" and durations.get_yscale() == "log"

    def test_several_devices(self):
        rows = self.rows(sizes=(1000, 3000)) + self.rows("Simulator", (8, 16))
        figure = benchmark.plot(rows, title="Title")
        labels = [t.get_text() for t in figure.legends[0].get_texts()]
        assert labels == ["GPU", "Simulator", "NumPy (CPU)"]
        assert figure.texts[0].get_text() == "Title"
        # not only powers of two: the values themselves
        assert [t.get_text() for t in figure.axes[0].get_xticklabels()] == \
            ["8", "16", "1,000", "3,000"]

    def test_no_measurement(self):
        with pytest.raises(ValueError, match="no measurement"):
            benchmark.plot([])

    def test_legend_inside_with_an_old_matplotlib(self, monkeypatch):
        from matplotlib.figure import Figure

        def old_legend(self, *args, loc=None, **kwargs):
            raise ValueError(f"'{loc}' is not a valid value for loc")

        monkeypatch.setattr(Figure, "legend", old_legend)
        figure = benchmark.plot(self.rows())
        assert figure.axes[0].get_legend() is not None


def test_a_case_and_its_timings_realize_their_interfaces():
    assert realizes(Case, Experiment) and realizes(CaseTiming, Measurement)
