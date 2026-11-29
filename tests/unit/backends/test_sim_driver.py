"""Driver of the simulator (unit: the device, the grid runner, the arrays, the buffers, the
streams, the events and the checking of the arrays are mocked)."""

from unittest.mock import create_autospec

import numpy as np
import pytest

from unigpu.backends.sim import driver as module
from unigpu.backends.sim.driver import SimBuffer, SimDriver, SimStream
from unigpu.backends.sim.executor import GridExecutor, GridRunner
from unigpu.core.device import Device
from unigpu.core.driver import Driver, KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import DeviceArray
from unigpu.core.streams import HostTimestampEvent, Stream
from unigpu.errors import UnigpuError

from ..mocks import mock_of, patched


def kernel_function(a, n):
    a[0] = n


@pytest.fixture
def runner():
    return mock_of(GridRunner)


@pytest.fixture
def made(monkeypatch):
    """The buffers, the streams and the events that the driver makes are mocks."""
    return {name: patched(monkeypatch, module, name) for name in ("SimBuffer", "SimStream")} | \
        {"SimEvent": patched_event(monkeypatch)}


def patched_event(monkeypatch):
    event = create_autospec(HostTimestampEvent)
    monkeypatch.setattr(module, "SimEvent", event)
    return event


@pytest.fixture
def driver(runner, made):
    return SimDriver(mock_of(Device), runner)


def test_the_grid_executor_is_a_grid_runner():
    assert issubclass(GridExecutor, GridRunner)


def test_the_buffers_are_host_buffers(driver, made):
    assert driver.allocate(16) is made["SimBuffer"].return_value
    made["SimBuffer"].assert_called_once_with(16)


def test_a_buffer_is_zeroed_host_memory():
    buffer = SimBuffer(16)
    assert buffer.nbytes == 16
    np.testing.assert_array_equal(buffer.data, np.zeros(16, np.uint8))


def test_streams_and_events_belong_to_the_driver(driver, made):
    stream = made["SimStream"]
    assert driver.default_stream is stream.return_value
    assert driver.create_stream() is stream.return_value
    assert stream.call_args_list == [((driver,),)] * 2
    assert driver.create_event(timing=False) is made["SimEvent"].return_value
    made["SimEvent"].assert_called_once_with(driver, False)


def test_the_runner_gets_checked_views_of_the_arrays_and_the_scalars(driver, runner,
                                                                     monkeypatch):
    checked = patched(monkeypatch, module, "checked")
    buffer = mock_of(SimBuffer, data=np.zeros(16, np.uint8))
    buffer.data[:8] = np.arange(2, dtype=np.float32).view(np.uint8)
    array = mock_of(DeviceArray, driver=driver, buffer=buffer, nbytes=8,
                    dtype=np.dtype(np.float32), shape=(2,))
    kernel = mock_of(KernelSpec, py_func=kernel_function)
    config = mock_of(LaunchConfig, stream=0)
    driver.launch(kernel, config, [array, 3])
    function, given, (checked_view, scalar) = runner.run.call_args.args
    assert function is kernel_function and given is config and scalar == 3
    assert checked_view is checked.return_value
    (view,) = checked.call_args.args
    assert view.dtype == np.float32 and view.tolist() == [0.0, 1.0]
    view[1] = 5
    assert buffer.data[4:8].view(np.float32)[0] == 5  # a view, not a copy


def test_arrays_of_another_driver_are_refused(driver):
    array = mock_of(DeviceArray, driver=SimDriver(mock_of(Device), mock_of(GridRunner)))
    with pytest.raises(UnigpuError, match="allocated on"):
        driver.launch(mock_of(KernelSpec, py_func=kernel_function),
                      mock_of(LaunchConfig, stream=0), [array])


def test_nothing_runs_on_a_stream_of_another_driver(driver, runner):
    stream = mock_of(Stream, driver=mock_of(Driver))
    with pytest.raises(UnigpuError, match="does not belong"):
        driver.launch(mock_of(KernelSpec, py_func=kernel_function),
                      mock_of(LaunchConfig, stream=stream), [])
    runner.run.assert_not_called()


def test_inspect_gives_the_python_source(driver):
    source = driver.inspect(mock_of(KernelSpec, py_func=kernel_function), [])
    assert source.startswith("def kernel_function(a, n):")


def test_a_buffer_writes_reads_and_copies_its_bytes():
    stream = mock_of(SimStream)
    source, target = SimBuffer(4), SimBuffer(4)
    source.write(np.array([1, 2], np.uint8), stream)
    target.copy_from(source, stream)
    out = np.empty(3, np.uint8)
    target.read(out, stream)
    assert out.tolist() == [1, 2, 0]
