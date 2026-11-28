"""Streams, events, buffers and kernels of OpenCL (unit: their driver is mocked; PyOpenCL and
its objects, which have no Python interface, are plain mocks)."""

from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.opencl import (MeasuredKernel, OpenCLBuffer, OpenCLDevice, OpenCLDriver,
                                    OpenCLEvent, OpenCLKernel, OpenCLStream)
from unigpu.core.memory import MIN_ALLOCATION
from unigpu.errors import UnigpuError

from ..mocks import mock_of, realizes


@pytest.fixture
def driver():
    """Mock of the OpenCL driver: its default stream has the queue ``default``."""
    owner = mock_of(OpenCLDriver, cl=Mock(name="pyopencl"), context="context",
                    device=mock_of(OpenCLDevice))
    owner.resolve_stream.return_value = mock_of(OpenCLStream, queue="default")
    return owner


def test_the_kernels_realize_their_interface():
    assert realizes(MeasuredKernel, OpenCLKernel)


def test_a_stream_waits_for_its_queue(driver):
    queue = Mock(name="queue")
    stream = OpenCLStream(driver, queue)
    stream.synchronize()
    queue.finish.assert_called_once_with()
    assert stream.driver is driver


@pytest.fixture
def event(driver):
    return OpenCLEvent(driver)


def test_an_event_not_recorded_is_neither_done_nor_timestamped(event, driver):
    event.synchronize()
    event.wait()
    assert event.query() is False
    driver.cl.enqueue_barrier.assert_not_called()
    with pytest.raises(UnigpuError, match="event not recorded"):
        event.timestamp_ns()


def test_a_recorded_event_is_a_timestamped_command(event, driver):
    event.record()
    driver.enqueue_timestamp.assert_called_once_with("default")
    marker = driver.enqueue_timestamp.return_value
    marker.profile.end = 1234
    marker.command_execution_status = driver.cl.command_execution_status.COMPLETE
    assert event.query() is True and event.timestamp_ns() == 1234
    event.synchronize()
    marker.wait.assert_called_once_with()
    event.wait()
    driver.cl.enqueue_barrier.assert_called_once_with("default", wait_for=[marker])


def test_a_buffer_is_allocated_in_the_context(driver):
    buffer = OpenCLBuffer(driver, 0)
    assert buffer.handle is driver.cl.Buffer.return_value and buffer.nbytes == 0
    driver.cl.Buffer.assert_called_once_with("context", driver.cl.mem_flags.READ_WRITE,
                                             size=MIN_ALLOCATION)
    driver.device.check_allocation.assert_called_once_with(0)


def test_the_copies_are_enqueued_on_their_stream_in_the_order_of_the_streams(driver):
    driver.cl.Buffer.side_effect = ["first", "second"]
    first, second = OpenCLBuffer(driver, 8), OpenCLBuffer(driver, 8)
    stream, data = mock_of(OpenCLStream, queue="queue"), np.zeros(2)
    first.write(data, stream)
    second.copy_from(first, stream)
    second.read(data, stream)
    assert [c.args for c in driver.cl.enqueue_copy.call_args_list] == [
        ("queue", "first", data), ("queue", "second", "first"), ("queue", data, "second")]
    assert driver.cl.enqueue_copy.call_args_list[1].kwargs == {"byte_count": 8}
    assert [c.args for c in driver.order_with_default_stream.call_args_list] == [(stream,)] * 3
