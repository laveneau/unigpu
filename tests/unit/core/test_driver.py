"""Unit tests of what the driver interfaces implement themselves: their abstract
methods, the buffers, the streams and the device arrays are mocks."""

from unittest import mock

import numpy as np
import pytest

from unigpu.core import driver as driver_module
from unigpu.core.device import Device
from unigpu.core.driver import Driver, MemoryManager, StreamManager
from unigpu.core.memory import MIN_ALLOCATION, ContiguousDeviceArray, DeviceArray
from unigpu.core.streams import Stream
from unigpu.errors import UnigpuError

from ..mocks import mock_of, realization_of


@pytest.fixture
def device():
    return mock_of(Device, key="fake:0:0")


@pytest.fixture
def default_stream():
    return mock_of(Stream)


@pytest.fixture
def arrays(monkeypatch):
    """The realization of DeviceArray made by the drivers: a mock that creates mocks."""
    arrays = mock.create_autospec(ContiguousDeviceArray)
    monkeypatch.setattr(driver_module, "ContiguousDeviceArray", arrays)
    return arrays


def a_driver(device, default_stream):
    return realization_of(Driver, device, properties={"default_stream": default_stream})


class TestMemoryManager:
    @pytest.mark.parametrize("shape, dtype, nbytes", [
        ((2, 3), np.float32, 24), (5, np.int8, 5), ((0,), np.float64, MIN_ALLOCATION),
        ((), np.int16, MIN_ALLOCATION)])
    def test_device_array_allocates_a_buffer_of_at_least_a_few_bytes(
            self, arrays, shape, dtype, nbytes):
        manager = realization_of(MemoryManager, properties={"device": None})
        buffer = manager.allocate.return_value
        assert manager.device_array(shape, dtype) is arrays.return_value
        manager.allocate.assert_called_once_with(nbytes)
        arrays.assert_called_once_with(manager, buffer, shape, np.dtype(dtype))

    def test_device_array_is_of_float64_by_default(self, arrays):
        manager = realization_of(MemoryManager, properties={"device": None})
        manager.device_array(2)
        arrays.assert_called_once_with(manager, manager.allocate.return_value, 2,
                                       np.dtype(np.float64))

    def test_to_device_copies_into_a_new_array(self, arrays):
        manager = realization_of(MemoryManager, properties={"device": None})
        host = np.arange(6, dtype=np.int32).reshape(2, 3)[:, ::-1]
        array = manager.to_device(host, stream="mine")
        assert array is arrays.return_value
        assert arrays.call_args.args[2:] == ((2, 3), np.dtype(np.int32))
        copied, stream = array.copy_to_device.call_args.args
        assert stream == "mine" and copied.flags.c_contiguous
        np.testing.assert_array_equal(copied, host)

    def test_own_accepts_its_arrays_only(self, device):
        manager = realization_of(MemoryManager, properties={"device": device})
        mine = mock_of(DeviceArray, driver=manager)
        assert manager.own(mine) is mine
        other = mock_of(DeviceArray, driver=mock_of(MemoryManager,
                                                    device=mock_of(Device, key="fake:0:1")))
        with pytest.raises(UnigpuError, match="allocated on fake:0:1, not on fake:0:0"):
            manager.own(other)


class TestStreamManager:
    def test_synchronize_waits_for_the_default_stream(self, default_stream):
        manager = realization_of(StreamManager, properties={
            "device": None, "default_stream": default_stream})
        manager.synchronize()
        default_stream.synchronize.assert_called_once_with()


class TestDriver:
    def test_is_the_driver_of_its_device(self, device, default_stream):
        driver = a_driver(device, default_stream)
        assert driver.device is device
        assert repr(driver) == "<MockedDriver fake:0:0>"

    @pytest.mark.parametrize("designation", [0, None])
    def test_zero_and_none_designate_the_default_stream(self, device, default_stream,
                                                        designation):
        assert a_driver(device, default_stream).resolve_stream(designation) is default_stream

    def test_its_own_streams_designate_themselves(self, device, default_stream):
        driver = a_driver(device, default_stream)
        stream = mock_of(Stream, driver=driver)
        assert driver.resolve_stream(stream) is stream

    @pytest.mark.parametrize("designation", [1, "stream", object()])
    def test_other_values_are_refused(self, device, default_stream, designation):
        with pytest.raises(UnigpuError, match="does not belong to device fake:0:0"):
            a_driver(device, default_stream).resolve_stream(designation)

    def test_streams_of_another_driver_are_refused(self, device, default_stream):
        driver = a_driver(device, default_stream)
        foreign = mock_of(Stream, driver=a_driver(device, default_stream))
        with pytest.raises(UnigpuError, match="does not belong"):
            driver.resolve_stream(foreign)
