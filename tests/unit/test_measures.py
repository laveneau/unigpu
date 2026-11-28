"""Measurement of a case on devices (unit: the public functions, the clock, the case,
the devices and the events are mocked)."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

from unigpu import api as public
from unigpu.benchmark import measures
from unigpu.benchmark.cases import CaseTiming, Experiment
from unigpu.benchmark.measures import BenchmarkWarning, Plan, Sampling
from unigpu.core.device import Device
from unigpu.core.streams import Event

from .mocks import mock_of, realizes

#: Duration of anything timed by the host clock, which moves a quarter of a second per reading.
TICK_MS = 250.0


@pytest.fixture
def clock(monkeypatch):
    readings = iter(range(1000))
    monkeypatch.setattr(measures, "time", SimpleNamespace(
        perf_counter=lambda: next(readings) * TICK_MS / 1e3))


@pytest.fixture
def event():
    """Start and end of every measurement: the device times the launches."""
    event = mock_of(Event)
    event.elapsed_time.return_value = 2.0
    return event


@pytest.fixture
def api(monkeypatch, clock, event):
    api = create_autospec(public)
    api.get_current_device.return_value = mock_of(Device, name="GPU")
    api.to_device.side_effect = lambda array: f"device {array}"
    api.event.return_value = event
    monkeypatch.setattr(measures, "api", api)
    return api


@pytest.fixture
def case():
    """A case of two arrays: its functions are mocks, that record their calls."""
    return mock_of(Experiment, name="addition", size_name="elements", bytes_moved=None,
                   flops=None, arrays=Mock(return_value=["a", "b"]), launch=Mock(),
                   reference=Mock(return_value="expected"), fetch=Mock(return_value="result"),
                   check=Mock(return_value=1), size_label=Mock(side_effect=lambda n: f"#{n}"))


def plan(sizes=(16,), repeats=1, budget_ms=1e6):
    sampling = mock_of(Sampling, repeats=repeats, budget_ms=budget_ms)
    sampling.sizes_for.side_effect = lambda case, device: list(sizes)
    return sampling


def test_the_plan_realizes_the_sampling():
    assert realizes(Plan, Sampling)


def test_the_plan_gives_its_sizes_or_those_of_the_case():
    case, device = mock_of(Experiment), mock_of(Device)
    case.sizes_for.return_value = [1 << 20]
    assert Plan(sizes=(8, 16)).sizes_for(case, device) == [8, 16]
    assert Plan(limit=1).sizes_for(case, device) == [1 << 20]
    case.sizes_for.assert_called_once_with(device, 1)


def test_a_case_is_measured_for_each_size_on_the_current_device(api, case):
    measurements = measures.run(case, plan=plan((16, 32)))
    device = api.get_current_device.return_value
    api.device_scope.assert_called_once_with(device)
    assert measurements == [
        CaseTiming(case="addition", device="GPU", size=size, label=f"#{size}", kernel_ms=2.0,
                   transfer_ms=2 * TICK_MS, numpy_ms=TICK_MS, correct=True, bytes_moved=None,
                   flops=None, size_name="elements") for size in (16, 32)]


def test_a_case_is_measured_on_a_chosen_device(api, case):
    device = mock_of(Device)
    sampling = plan()
    measures.run(case, device, sampling)
    api.device_scope.assert_called_once_with(device)
    sampling.sizes_for.assert_called_once_with(case, device)


def test_the_result_of_a_launch_is_checked_against_the_reference(api, case):
    case.check.return_value = 0
    (measurement,) = measures.run(case, plan=plan())
    case.reference.assert_called_once_with("a", "b")
    case.check.assert_called_once_with("result", "expected")
    assert measurement.correct is False


def test_the_result_is_computed_on_fresh_device_arrays(api, case):
    measures.run(case, plan=plan(repeats=2))
    assert [c.args for c in case.launch.call_args_list] == [("device a", "device b")] * 4
    assert api.to_device.call_count == 2 * 2   # for the measurements, then for the result
    case.fetch.assert_called_once_with("device a", "device b")


def test_the_events_time_the_launches(api, case, event):
    measures.run(case, plan=plan())
    event.record.assert_called_with()
    event.synchronize.assert_called_once_with()
    event.elapsed_time.assert_called_once_with(event)


def test_events_that_do_not_time_fall_back_to_the_host_clock(api, case, event):
    event.elapsed_time.return_value = -1.0
    (measurement,) = measures.run(case, plan=plan())
    assert measurement.kernel_ms == TICK_MS


@pytest.mark.parametrize("repeats, budget_ms, kernel_ms", [(3, 1e6, 2.0), (3, 2.5, 1.5),
                                                           (1, 1e6, 1.0)])
def test_the_median_is_kept_until_the_repeats_or_the_budget_run_out(api, case, event, repeats,
                                                                     budget_ms, kernel_ms):
    event.elapsed_time.side_effect = [1.0, 2.0, 9.0]
    (measurement,) = measures.run(case, plan=plan(repeats=repeats, budget_ms=budget_ms))
    assert measurement.kernel_ms == kernel_ms


def test_the_volumes_of_a_case_are_measured_when_known(api, case):
    case.bytes_moved, case.flops = (lambda size: 12 * size), (lambda size: 2 * size)
    (measurement,) = measures.run(case, plan=plan())
    assert (measurement.bytes_moved, measurement.flops) == (12 * 16, 2 * 16)


def test_a_comparison_measures_every_device_by_default(api, case):
    api.list_devices.return_value = [mock_of(Device), mock_of(Device)]
    assert len(measures.compare(case, plan=plan())) == 2
    assert [c.args for c in api.device_scope.call_args_list] == \
        [(d,) for d in api.list_devices.return_value]


def test_a_device_that_fails_is_reported_and_the_others_go_on(api, case):
    broken, working = mock_of(Device, name="Broken"), mock_of(Device)
    sampling = plan()
    sampling.sizes_for.side_effect = lambda case, device: [16] if device is working else 1 / 0
    with pytest.warns(BenchmarkWarning, match="addition on Broken: ZeroDivisionError: division"):
        measurements = measures.compare(case, [broken, working], sampling)
    assert len(measurements) == 1
