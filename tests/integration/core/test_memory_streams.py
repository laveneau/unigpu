"""Device arrays, streams, events, argument preparation, driver."""

import time

import numpy as np
import pytest

from unigpu.core.arguments import prepare_arguments
from unigpu.core.device import DeviceType
from unigpu.core.layout import CLayout
from unigpu.core.memory import Buffer, ContiguousDeviceArray
from unigpu.core.streams import HostTimestampEvent, event_elapsed_time
from unigpu.errors import LaunchError, UnigpuError, UnigpuPerformanceWarning

from fakes.platforms import FakeProvider


def new_driver():
    device = FakeProvider("sim", [[DeviceType.SIMULATOR]]).get_platforms()[0].get_devices()[0]
    return device.create_driver()


@pytest.fixture
def driver():
    return new_driver()


class HugeBuffer(Buffer):
    """Fake buffer of a very large size (never allocated)."""

    def write(self, data, stream):
        raise AssertionError

    read = copy_from = write


class TestDeviceArray:
    def test_properties(self, driver):
        array = driver.device_array((2, 3), np.int16)
        assert (array.shape, array.ndim, array.size, array.itemsize, array.nbytes) == \
            ((2, 3), 2, 6, 2, 12)
        assert array.strides == (6, 2) and len(array) == 2 and array.is_c_contiguous()
        assert array.device is driver.device and "shape=(2, 3)" in repr(array)

    def test_validation(self, driver):
        buffer = driver.allocate(8)
        with pytest.raises(ValueError, match="negative"):
            ContiguousDeviceArray(driver, buffer, CLayout.create((-1,), np.int8))
        with pytest.raises(ValueError, match="exceeds"):
            ContiguousDeviceArray(driver, buffer, CLayout.create((3,), np.float32))
        scalar = ContiguousDeviceArray(driver, buffer, CLayout.create((), np.float32))
        with pytest.raises(TypeError):
            len(scalar)

    def test_round_trip(self, driver):
        host = np.arange(6, dtype=np.float32).reshape(2, 3)
        array = driver.to_device(host)
        np.testing.assert_array_equal(array.copy_to_host(), host)
        array.copy_to_device(host[::-1].copy())
        np.testing.assert_array_equal(array.copy_to_host(), host[::-1])
        with pytest.raises(ValueError, match="shape"):
            array.copy_to_device(np.zeros(6))

    def test_copy_to_host_into_read_only_or_strided_arrays(self, driver):
        array = driver.to_device(np.arange(4, dtype=np.int32))
        strided = np.zeros(8, np.int32)[::2]
        array.copy_to_host(strided)
        np.testing.assert_array_equal(strided, np.arange(4))

    def test_device_to_device(self, driver):
        source = driver.to_device(np.arange(4, dtype=np.int32))
        target = driver.device_array(4, np.int32)
        target.copy_to_device(source)
        np.testing.assert_array_equal(target.copy_to_host(), np.arange(4))
        with pytest.raises(ValueError, match="different"):
            target.copy_to_device(new_driver().device_array(4, np.int32))

    def test_views(self, driver):
        array = driver.to_device(np.arange(12, dtype=np.int32))
        assert array.reshape(3, 4).shape == (3, 4) and array.reshape((2, -1)).shape == (2, 6)
        assert array.reshape(3, 4).ravel().shape == (12,)
        assert array.view(np.uint8).shape == (48,) and array.view(np.int64).shape == (6,)
        np.testing.assert_array_equal(array.reshape(3, 4).copy_to_host(),
                                      np.arange(12).reshape(3, 4))
        for bad in ((5, -1), (-1, -1), (5,), (0, -1)):
            with pytest.raises(ValueError):
                array.reshape(*bad)
        with pytest.raises(ValueError, match="compatible"):
            driver.device_array(3, np.int8).view(np.int16)
        assert driver.device_array(0, np.int8).reshape(0, 5).shape == (0, 5)


class TestStreamsAndEvents:
    def test_resolve_stream(self, driver):
        assert driver.resolve_stream(0) is driver.default_stream
        assert driver.resolve_stream(None) is driver.default_stream
        stream = driver.create_stream()
        assert driver.resolve_stream(stream) is stream
        with pytest.raises(UnigpuError, match="stream"):
            driver.resolve_stream(new_driver().create_stream())
        with pytest.raises(UnigpuError, match="stream"):
            driver.resolve_stream(3)
        assert "SimStream" in repr(stream)

    def test_auto_synchronize(self, driver):
        stream = driver.create_stream()
        synchronized = []
        stream.synchronize = lambda: synchronized.append(True)
        with stream.auto_synchronize() as entered:
            assert entered is stream
        assert synchronized == [True]

    def test_host_timestamp_events(self, driver):
        start, end = driver.create_event(), driver.create_event()
        assert isinstance(start, HostTimestampEvent) and not start.query()
        start.record()
        time.sleep(0.002)
        end.record(driver.default_stream)
        end.synchronize()
        end.wait()
        assert end.query() and event_elapsed_time(start, end) >= 1.0

    def test_elapsed_time_errors(self, driver):
        start, end = driver.create_event(), driver.create_event()
        with pytest.raises(UnigpuError, match="recorded"):
            start.elapsed_time(end)
        with pytest.raises(UnigpuError, match="not recorded"):
            start.timestamp_ns()
        start.record()
        end.record()
        with pytest.raises(UnigpuError, match="timing"):
            start.elapsed_time(driver.create_event(timing=False))
        foreign = new_driver().create_event()
        foreign.record()
        with pytest.raises(UnigpuError, match="different"):
            start.elapsed_time(foreign)


class TestPrepareArguments:
    def test_device_arrays_and_scalars_pass_through(self, driver):
        array = driver.device_array(4, np.float32)
        prepared = prepare_arguments(driver, [array, 3, 2.5, True, np.float32(1)],
                                     driver.default_stream)
        assert prepared.values[0] is array and prepared.values[1:] == [3, 2.5, True, 1.0]
        assert prepared.writebacks == []

    def test_host_arrays_are_transferred_and_copied_back(self, driver):
        host = np.zeros(4, np.float32)
        with pytest.warns(UnigpuPerformanceWarning):
            prepared = prepare_arguments(driver, [host], driver.default_stream)
        device_array = prepared.values[0]
        device_array.copy_to_device(np.ones(4, np.float32))
        prepared.finish(driver.default_stream)
        np.testing.assert_array_equal(host, 1)

    def test_read_only_host_arrays_are_not_written(self, driver):
        host = np.zeros(4, np.float32)
        host.flags.writeable = False
        with pytest.warns(UnigpuPerformanceWarning):
            prepared = prepare_arguments(driver, [host], driver.default_stream)
        prepared.values[0].copy_to_device(np.ones(4, np.float32))
        prepared.finish(driver.default_stream)
        assert (host == 0).all()

    def test_rejected_arguments(self, driver):
        with pytest.raises(UnigpuError, match="unsupported"):
            prepare_arguments(driver, ["text"], driver.default_stream)
        with pytest.raises(UnigpuError, match="allocated on"):
            prepare_arguments(driver, [new_driver().device_array(2)], driver.default_stream)
        huge = ContiguousDeviceArray(driver, HugeBuffer(2 ** 40),
                                     CLayout.create((2 ** 32,), np.uint8))
        with pytest.raises(LaunchError, match="too large"):
            prepare_arguments(driver, [huge], driver.default_stream)


def test_driver_repr_and_synchronize(driver):
    assert "SimDriver" in repr(driver)
    driver.synchronize()
