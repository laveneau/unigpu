"""Driver of the simulator (unit: the device, the grid runner and the arrays are mocked)."""

import numpy as np
import pytest

from unigpu.backends.sim.checked import CheckedArray
from unigpu.backends.sim.driver import SimBuffer, SimDriver, SimStream
from unigpu.backends.sim.executor import GridExecutor, GridRunner
from unigpu.core.device import Device
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import DeviceArray
from unigpu.core.streams import HostTimestampEvent
from unigpu.errors import UnigpuError

from ..mocks import mock_of


def kernel_function(a, n):
    a[0] = n


@pytest.fixture
def runner():
    return mock_of(GridRunner)


@pytest.fixture
def driver(runner):
    return SimDriver(mock_of(Device), runner)


def test_the_grid_executor_is_a_grid_runner():
    assert issubclass(GridExecutor, GridRunner)


def test_buffers_are_zeroed_host_memory(driver):
    buffer = driver.allocate(16)
    assert isinstance(buffer, SimBuffer) and buffer.nbytes == 16
    np.testing.assert_array_equal(buffer.data, np.zeros(16, np.uint8))


def test_streams_and_events_belong_to_the_driver(driver):
    stream, event = driver.create_stream(), driver.create_event(timing=False)
    assert isinstance(stream, SimStream) and stream.driver is driver
    assert driver.default_stream.driver is driver and driver.default_stream is not stream
    assert isinstance(event, HostTimestampEvent) and event.driver is driver
    assert not event.timing


def test_the_runner_gets_checked_views_of_the_arrays_and_the_scalars(driver, runner):
    buffer = SimBuffer(16)
    buffer.data[:8] = np.arange(2, dtype=np.float32).view(np.uint8)
    array = mock_of(DeviceArray, driver=driver, buffer=buffer, nbytes=8,
                    dtype=np.dtype(np.float32), shape=(2,))
    kernel, config = mock_of(KernelSpec, py_func=kernel_function), mock_of(LaunchConfig)
    driver.launch(kernel, config, [array, 3])
    function, given, (view, scalar) = runner.run.call_args.args
    assert function is kernel_function and given is config and scalar == 3
    assert isinstance(view, CheckedArray) and view.tolist() == [0.0, 1.0]
    view[1] = 5
    assert buffer.data[4:8].view(np.float32)[0] == 5  # a view, not a copy


def test_arrays_of_another_driver_are_refused(driver):
    array = mock_of(DeviceArray, driver=SimDriver(mock_of(Device), mock_of(GridRunner)))
    with pytest.raises(UnigpuError, match="allocated on"):
        driver.launch(mock_of(KernelSpec, py_func=kernel_function), mock_of(LaunchConfig),
                      [array])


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
