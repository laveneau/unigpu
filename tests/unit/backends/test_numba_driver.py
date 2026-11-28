"""Driver of a numba device (unit: the device, the limitations and the rebinder are
mocked; numba's module and its objects, which have no Python interface, are plain mocks)."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from unigpu.backends.numba_backend import driver as module
from unigpu.backends.numba_backend.discovery import NumbaDevice
from unigpu.backends.numba_backend.driver import NumbaBuffer, NumbaDriver, NumbaEvent
from unigpu.backends.numba_backend.limitations import Limitations
from unigpu.backends.numba_backend.rebinding import KernelRebinder
from unigpu.core.dims import Extent3
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import DeviceArray
from unigpu.errors import CompilationError

from ..mocks import mock_of


@pytest.fixture
def numba():
    """``numba.cuda``: each GPU is a context in which the calls are logged."""
    cuda = Mock(name="numba.cuda")
    cuda.log = []
    gpu = MagicMock()
    gpu.__enter__.side_effect = lambda: cuda.log.append("enter")
    cuda.gpus = MagicMock()
    cuda.gpus.__getitem__.side_effect = lambda index: cuda.log.append(index) or gpu
    return cuda


@pytest.fixture
def rebinder(monkeypatch):
    double = mock_of(KernelRebinder)
    monkeypatch.setattr(module, "rebinder_for", lambda numba: double)
    return double


@pytest.fixture
def limitations():
    return mock_of(Limitations)


@pytest.fixture
def driver(numba, rebinder, limitations):
    return NumbaDriver(mock_of(NumbaDevice, index=1), numba, limitations)


def test_each_operation_runs_in_the_context_of_its_gpu(driver, numba):
    numba.log.clear()
    driver.synchronize()
    numba.synchronize.assert_called_once_with()
    assert numba.log == [1, "enter"]


def test_a_module_without_gpus_has_a_single_context(rebinder):
    cuda = Mock(spec=["default_stream", "synchronize"])
    NumbaDriver(mock_of(NumbaDevice, index=0), cuda).synchronize()
    cuda.synchronize.assert_called_once_with()


def test_the_streams_are_those_of_numba(driver, numba):
    assert driver.default_stream.raw is numba.default_stream.return_value
    stream = driver.create_stream()
    assert stream.raw is numba.stream.return_value
    stream.synchronize()
    stream.raw.synchronize.assert_called_once_with()


def test_the_events_are_those_of_numba(driver, numba):
    event = driver.create_event(timing=False)
    numba.event.assert_called_once_with(timing=False)
    event.record()
    event.raw.record.assert_called_once_with(driver.default_stream.raw)
    event.synchronize()
    event.raw.synchronize.assert_called_once_with()
    event.wait()
    event.raw.wait.assert_called_once_with(driver.default_stream.raw)


def test_the_simulator_of_numba_creates_its_events_without_argument(driver, numba):
    def event(**options):
        if options:
            raise TypeError("event() takes no keyword arguments")
        return "event"
    numba.event.side_effect = event
    assert driver.create_event().raw == "event"


def test_an_event_is_done_when_numba_says_so(driver, numba):
    event = driver.create_event()
    event.raw.query.return_value = 0
    assert event.query() is False


def test_an_event_without_query_is_done_once_recorded(driver):
    event = NumbaEvent(driver, Mock(spec=["record"]), True)
    assert event.query() is False
    event.record()
    assert event.query() is True


def test_the_elapsed_time_is_measured_by_numba(driver, numba):
    numba.event.side_effect = lambda timing: Mock(name="event")
    start, end = driver.create_event(), driver.create_event()
    start.raw.elapsed_time.return_value = 2
    start.record()
    end.record()
    assert start.elapsed_time(end) == 2.0
    start.raw.elapsed_time.assert_called_once_with(end.raw)


class Raw:
    """numba device array of bytes, its slices sharing its log."""

    def __init__(self, size, log=None, name="raw"):
        self.size, self.log, self.name = size, [] if log is None else log, name

    def __getitem__(self, part):
        return Raw(part.stop, self.log, f"{self.name}[:{part.stop}]")

    def copy_to_device(self, data, stream):
        self.log.append((self.name, "to device", getattr(data, "name", "data"), stream))

    def copy_to_host(self, out, stream):
        self.log.append((self.name, "to host", stream))

    def view(self, dtype):
        self.log.append((self.name, "view", dtype))
        return self

    def reshape(self, shape):
        self.log.append((self.name, "reshape", shape))
        return self


def test_a_buffer_is_an_array_of_bytes_of_numba(driver, numba):
    numba.device_array.return_value = Raw(16)
    buffer = driver.allocate(16)
    numba.device_array.assert_called_once_with(16, dtype=np.uint8)
    assert isinstance(buffer, NumbaBuffer) and buffer.nbytes == 16


def test_the_copies_of_a_buffer_are_made_on_their_stream(driver):
    stream = driver.default_stream
    buffer, other = NumbaBuffer(Raw(8), driver.activated), NumbaBuffer(Raw(4, name="other"),
                                                                       driver.activated)
    buffer.write(np.zeros(2, np.uint8), stream)
    buffer.read(np.zeros(3, np.uint8), stream)
    buffer.copy_from(other, stream)
    assert buffer.raw.log == [("raw[:2]", "to device", "data", stream.raw),
                              ("raw[:3]", "to host", stream.raw),
                              ("raw[:4]", "to device", "other", stream.raw)]


@pytest.mark.parametrize("nbytes, name", [(8, "raw"), (4, "raw[:4]")])
def test_a_typed_view_covers_the_bytes_of_the_array(driver, nbytes, name):
    buffer = NumbaBuffer(Raw(8), driver.activated)
    array = mock_of(DeviceArray, nbytes=nbytes, dtype=np.dtype(np.float32), shape=(nbytes // 4,))
    buffer.typed(array)
    assert buffer.raw.log == [(name, "view", np.dtype(np.float32)),
                              (name, "reshape", (nbytes // 4,))]


@pytest.fixture
def kernel():
    return mock_of(KernelSpec)


def launch(driver, kernel, args=()):
    config = mock_of(LaunchConfig, griddim=Extent3(4, 1, 1), blockdim=Extent3(32, 1, 1),
                     stream=0, sharedmem=64)
    driver.launch(kernel, config, list(args))


def test_a_kernel_is_compiled_once_after_its_limitations_are_checked(driver, kernel, rebinder,
                                                                     limitations):
    launch(driver, kernel)
    launch(driver, kernel)
    limitations.check.assert_called_once_with(kernel)
    rebinder.kernel.assert_called_once_with(kernel)


def test_a_kernel_beyond_the_limitations_is_not_compiled(driver, kernel, rebinder, limitations):
    limitations.check.side_effect = CompilationError("not supported")
    with pytest.raises(CompilationError):
        launch(driver, kernel)
    rebinder.kernel.assert_not_called()


def test_a_launch_passes_the_typed_views_of_the_arrays(driver, kernel, rebinder):
    buffer = Mock(spec=["typed"])
    array = mock_of(DeviceArray, driver=driver, buffer=buffer)
    launch(driver, kernel, (array, 3))
    dispatcher = rebinder.kernel.return_value
    dispatcher.__getitem__.assert_called_once_with(((4, 1, 1), (32, 1, 1),
                                                    driver.default_stream.raw, 64))
    dispatcher.__getitem__.return_value.assert_called_once_with(
        buffer.typed.return_value, 3)


@pytest.fixture
def typeof(monkeypatch):
    numba = SimpleNamespace(typeof=lambda value: f"type of {value}")
    monkeypatch.setitem(sys.modules, "numba", numba)
    return numba


def test_inspect_gives_the_assembly_of_the_kernel(driver, kernel, rebinder, typeof):
    dispatcher = rebinder.kernel.return_value
    dispatcher.inspect_asm.return_value = "ptx"
    assert driver.inspect(kernel, [3]) == "ptx"
    dispatcher.compile.assert_called_once_with(("type of 3",))


def test_inspect_joins_the_assemblies_of_each_signature(driver, kernel, rebinder, typeof):
    rebinder.kernel.return_value.inspect_asm.return_value = {"a": "first", "b": "second"}
    assert driver.inspect(kernel, []) == "first\nsecond"


def test_inspect_explains_why_the_assembly_is_unavailable(driver, kernel, rebinder, typeof):
    rebinder.kernel.return_value.compile.side_effect = RuntimeError("no NVVM")
    assert driver.inspect(kernel, []) == "(PTX code unavailable: no NVVM)"
