"""Benchmarks run on the simulator: measurements, checks and comparison of devices."""

import time
import warnings

import numpy as np
import pytest

import unigpu as gpu
from unigpu import benchmark
from unigpu.benchmark import BenchmarkWarning, Case, measures
from unigpu.core.device import DeviceType


@gpu.jit
def addition(a, b, c):
    i = gpu.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]


@gpu.jit
def accumulate(a, out):
    i = gpu.grid(1)
    if i < out.size:
        out[i] += a[i]          # each launch adds: fresh data are needed


def vector_case(**changes):
    options = {
        "name": "addition",
        "arrays": lambda n: (np.arange(n, dtype=np.float32), np.ones(n, np.float32),
                             np.zeros(n, np.float32)),
        "launch": lambda a, b, c: addition[(c.size + 63) // 64, 64](a, b, c),
        "reference": lambda a, b, c: a + b,
        "sizes": [1 << 20, 1 << 22], "simulator_sizes": [16, 32, 64],
        "bytes_moved": lambda n: 12 * n,
    }
    options.update(changes)
    return Case(**options)


def test_run_measures_and_checks_each_size(sim_device):
    results = benchmark.run(vector_case(), plan=benchmark.Plan(limit=2))
    assert [m.size for m in results] == [16, 32] and all(m.correct for m in results)
    first = results[0]
    assert first.device == sim_device.name and first.case == "addition"
    assert first.kernel_ms > 0 and first.transfer_ms > 0 and first.numpy_ms >= 0
    assert first.bytes_moved == 12 * 16 and first.flops is None
    assert first.size_name == "number of elements" and first.label == "16"


def test_kernels_that_accumulate_are_checked_on_fresh_data(sim_device):
    case = vector_case(arrays=lambda n: (np.ones(n, np.float32), np.zeros(n, np.float32)),
                       launch=lambda a, out: accumulate[1, 64](a, out),
                       reference=lambda a, out: out + a, flops=lambda n: n)
    (result,) = benchmark.run(case, plan=benchmark.Plan(sizes=[32], repeats=4))
    assert result.correct and result.flops == 32


def test_events_without_timing_fall_back_to_the_host_clock(sim_device, monkeypatch):
    class UntimedEvent:          # like numba-cuda's simulator: duration -1
        def record(self, stream=0):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return -1.0

    monkeypatch.setattr(measures.api, "event", UntimedEvent)
    case = vector_case(launch=lambda a, b, c: time.sleep(0.002))
    (result,) = benchmark.run(case, plan=benchmark.Plan(sizes=[16], repeats=1))
    assert result.kernel_ms >= 2.0


def test_a_wrong_result_is_reported(sim_device):
    case = vector_case(reference=lambda a, b, c: a - b)
    (result,) = benchmark.run(case, sim_device, benchmark.Plan(sizes=[16]))
    assert not result.correct


class BrokenDevice:
    """Device whose driver cannot be created."""

    name, device_type = "broken GPU", DeviceType.GPU

    def create_driver(self):
        raise RuntimeError("missing driver")


def test_compare_runs_every_device_and_reports_failures(sim_device, monkeypatch):
    monkeypatch.setattr(measures.api, "list_devices", lambda: [sim_device, BrokenDevice()])
    with pytest.warns(BenchmarkWarning,
                      match="addition on broken GPU: RuntimeError: missing driver"):
        results = benchmark.compare(vector_case(), plan=benchmark.Plan(limit=1))
    assert [m.device for m in results] == [sim_device.name]


def test_compare_on_chosen_devices(sim_device):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = benchmark.compare(vector_case(), [sim_device], benchmark.Plan(limit=1, repeats=1))
    assert len(results) == 1
