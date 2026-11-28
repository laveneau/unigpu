"""Contract of the drivers: what the devices, the arrays, the streams and the events may
expect of every backend (Liskov substitution), checked on each realization, for the memory and
the streams. The devices, the libraries of the backends and the translations of the kernels are
replaced by fakes whose commands complete only when waited for."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal.driver import MetalDriver
from unigpu.backends.numba_backend.driver import NumbaDriver
from unigpu.backends.opencl import OpenCLDriver
from unigpu.backends.sim.driver import SimDriver
from unigpu.core.driver import Driver
from unigpu.core.memory import Buffer
from unigpu.core.streams import Event, Stream
from unigpu.errors import UnigpuError

from fakes.libraries import Command, FakeNumba, FakeOpenCL, Queue
from unit.mocks import realizes


def device(**attributes):
    """Fake device: its key, its name and its allocation check."""
    return SimpleNamespace(key="gpu:1", name="gpu", index=0, check_allocation=Mock(),
                           **attributes)


class DriverContract:
    """What every driver guarantees; a realization creates drivers and submits commands."""

    realization: type

    def driver(self):
        raise NotImplementedError

    def submitted(self, stream):
        """A command submitted to ``stream``."""
        raise NotImplementedError

    def test_it_is_a_driver(self):
        assert realizes(self.realization, Driver)
        assert isinstance(self.driver(), self.realization)

    def test_it_names_its_device(self):
        driver = self.driver()
        assert driver.device.key == "gpu:1" and "gpu:1" in repr(driver)

    @pytest.mark.parametrize("nbytes", [1, 64])
    def test_it_allocates_the_buffers_asked_for(self, nbytes):
        buffer = self.driver().allocate(nbytes)
        assert isinstance(buffer, Buffer) and buffer.nbytes >= nbytes

    def test_its_arrays_are_its_own(self):
        driver = self.driver()
        array = driver.device_array((2, 3), np.float32)
        assert (array.shape, array.dtype) == ((2, 3), np.float32)
        assert array.driver is driver and driver.own(array) is array

    def test_the_arrays_of_another_driver_are_refused(self):
        with pytest.raises(UnigpuError, match="allocated on"):
            self.driver().own(self.driver().device_array(4))

    @pytest.mark.parametrize("value", [0, None])
    def test_zero_or_none_is_the_default_stream(self, value):
        driver = self.driver()
        assert driver.resolve_stream(value) is driver.default_stream
        assert isinstance(driver.default_stream, Stream)
        assert driver.default_stream.driver is driver

    def test_a_new_stream_is_its_own(self):
        driver = self.driver()
        stream = driver.create_stream()
        assert stream is not driver.default_stream and stream.driver is driver
        assert driver.resolve_stream(stream) is stream

    @pytest.mark.parametrize("value", [1, "stream"])
    def test_a_value_that_is_not_a_stream_is_refused(self, value):
        with pytest.raises(UnigpuError, match="does not belong"):
            self.driver().resolve_stream(value)

    def test_the_streams_of_another_driver_are_refused(self):
        with pytest.raises(UnigpuError, match="does not belong"):
            self.driver().resolve_stream(self.driver().create_stream())

    @pytest.mark.parametrize("timing", [True, False])
    def test_it_creates_events(self, timing):
        driver = self.driver()
        event = driver.create_event(timing)
        assert isinstance(event, Event) and event.driver is driver

    def test_synchronizing_waits_for_the_commands_of_every_stream(self):
        driver = self.driver()
        kept = driver.create_stream()
        commands = [self.submitted(driver.default_stream), self.submitted(kept),
                    self.submitted(driver.create_stream())]  # a stream the user dropped
        driver.synchronize()
        assert all(command.completed for command in commands)


class TestSimDriver(DriverContract):
    realization = SimDriver

    def driver(self):
        return SimDriver(device(), Mock(name="runner"))

    def submitted(self, stream):
        return SimpleNamespace(completed=True)


class TestOpenCLDriver(DriverContract):
    realization = OpenCLDriver

    def driver(self):
        return OpenCLDriver(device(cl_device="cl-device"), FakeOpenCL, Mock(name="translation"))

    def submitted(self, stream):
        """As the launches and the copies do: ordered with the default stream, then queued."""
        stream.driver.order_with_default_stream(stream)
        return stream.queue.submit()


class TestMetalDriver(DriverContract):
    realization = MetalDriver

    def driver(self):
        mtl_device = SimpleNamespace(newCommandQueue=Queue,
                                     newBufferWithLength_options_=lambda length, mode: length)
        return MetalDriver(device(mtl_device=mtl_device), Mock(name="bridge"),
                           Mock(name="translation"))

    def submitted(self, stream):
        """As the launches do: ordered with the default stream, then committed."""
        stream.driver.order_with_default_stream(stream)
        command = Command()
        stream.submit(command)
        return command


class TestNumbaDriver(DriverContract):
    realization = NumbaDriver

    def driver(self):
        return NumbaDriver(device(), FakeNumba())

    def submitted(self, stream):
        return stream.raw.submit()
