"""Streams and buffers of Metal (unit: their driver, its device and bridge, the messages to
Objective-C and the formatting of the sizes are mocked; the Objective-C objects, which have no
Python interface, are plain mocks)."""

from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal import driver as metal_driver
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import MetalBuffer, MetalDevice, MetalDriver, MetalStream
from unigpu.core.memory import MIN_ALLOCATION
from unigpu.errors import DeviceMemoryError, UnigpuError

from ..mocks import mock_of, patched
from .metal_doubles import patched_messages


@pytest.fixture(autouse=True)
def messages(monkeypatch):
    patched_messages(monkeypatch)


@pytest.fixture
def driver():
    return mock_of(MetalDriver, mtl_device=Mock(name="MTLDevice"), bridge=mock_of(ObjCBridge),
                   device=mock_of(MetalDevice, name="gpu"))


def test_a_stream_waits_for_the_command_buffers_it_submitted(driver):
    stream = MetalStream(driver, "queue")
    command_buffer = Mock(name="MTLCommandBuffer")
    command_buffer.error.return_value = None
    stream.submit(command_buffer)
    command_buffer.commit.assert_called_once_with()
    stream.synchronize()
    stream.synchronize()
    command_buffer.waitUntilCompleted.assert_called_once_with()
    assert (stream.driver, stream.queue) == (driver, "queue")


def test_an_execution_error_is_reported_at_the_synchronization(driver):
    stream = MetalStream(driver, "queue")
    command_buffer = Mock(name="MTLCommandBuffer")
    command_buffer.error.return_value.localizedDescription.return_value = "timeout"
    stream.submit(command_buffer)
    with pytest.raises(UnigpuError, match="Metal execution error: timeout"):
        stream.synchronize()


def test_a_buffer_is_allocated_in_shared_storage(driver):
    buffer = MetalBuffer(driver, 0)
    assert buffer.handle is driver.mtl_device.newBufferWithLength_options_.return_value
    driver.mtl_device.newBufferWithLength_options_.assert_called_once_with(MIN_ALLOCATION, 0)
    driver.device.check_allocation.assert_called_once_with(0)


def test_a_buffer_refused_by_metal_is_an_error(driver, monkeypatch):
    size = patched(monkeypatch, metal_driver, "format_bytes", return_value="1 KiB")
    driver.mtl_device.newBufferWithLength_options_.return_value = None
    with pytest.raises(DeviceMemoryError, match=r"Metal could not allocate 1 KiB on gpu"):
        MetalBuffer(driver, 1024)
    size.assert_called_once_with(1024)


def test_a_buffer_is_read_and_written_through_its_host_view_once_synchronized(driver):
    memory = {}
    driver.mtl_device.newBufferWithLength_options_.side_effect = lambda n, mode: n + len(memory)
    driver.bridge.host_view.side_effect = lambda handle: memory.setdefault(
        handle, np.zeros(8, np.uint8))
    stream = mock_of(MetalStream)
    source, target = MetalBuffer(driver, 4), MetalBuffer(driver, 4)
    source.write(np.array([1, 2, 3], np.uint8), stream)
    target.copy_from(source, stream)
    out = np.empty(4, np.uint8)
    target.read(out, stream)
    assert out.tolist() == [1, 2, 3, 0] and driver.synchronize.call_count == 3
