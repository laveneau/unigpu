"""Benchmarks shown as a chart, drawn by matplotlib."""

import pytest

from unigpu import benchmark
from unigpu.benchmark.cases import CaseTiming


def measurement(**changes):
    values = {"case": "cas", "device": "GPU", "size": 1024, "label": "1,024",
              "kernel_ms": 2.0, "transfer_ms": 6.0, "numpy_ms": 4.0, "correct": True}
    values.update(changes)
    return CaseTiming(**values)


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
