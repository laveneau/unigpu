"""Benchmarks: the cases and their timings."""

from types import SimpleNamespace

import numpy as np

from unigpu import benchmark
from unigpu.benchmark import Case
from unigpu.benchmark.cases import CaseTiming, Experiment, Measurement, grouped
from unigpu.core.device import DeviceType

from .mocks import realizes


def measurement(**changes):
    values = {"case": "cas", "device": "GPU", "size": 1024, "label": "1,024",
              "kernel_ms": 2.0, "transfer_ms": 6.0, "numpy_ms": 4.0, "correct": True}
    values.update(changes)
    return CaseTiming(**values)


def test_default_helpers():
    assert benchmark.format_count(1048576) == "1,048,576"
    assert benchmark.close_enough(np.float32([1, 2]), [1, 2.00001])
    assert not benchmark.close_enough(np.float32([1, 2]), [1, 3])
    assert benchmark.fetch_last(None, SimpleNamespace(copy_to_host=lambda: "host")) == "host"


def test_the_measurements_are_grouped_by_key_in_order_of_appearance():
    rows = ["GPU 1", "CPU 1", "GPU 2"]
    assert grouped(rows, lambda row: row.split()[0]) == [("GPU", ["GPU 1", "GPU 2"]),
                                                         ("CPU", ["CPU 1"])]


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


def test_a_case_and_its_timings_realize_their_interfaces():
    assert realizes(Case, Experiment) and realizes(CaseTiming, Measurement)
