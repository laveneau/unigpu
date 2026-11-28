"""Driver of a numba device, its streams, events and buffers (unit: the device, the
limitations, the rebinder, the cache of the kernels, the dimensions and the objects that each
class makes or uses are mocked; numba's module and its objects, which have no Python interface,
are plain mocks)."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, Mock

import numpy as np
import pytest

from unigpu.backends.numba_backend import driver as module
from unigpu.backends.numba_backend.discovery import NumbaDevice
from unigpu.backends.numba_backend.driver import (NumbaBuffer, NumbaDriver, NumbaEvent,
                                                  NumbaStream)
from unigpu.backends.numba_backend.limitations import Limitations
from unigpu.backends.numba_backend.rebinding import KernelRebinder
from unigpu.core.cache import CompilationCache
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import DeviceArray
from unigpu.errors import CompilationError

from ..dims_doubles import dims
from ..mocks import mock_of, patched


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
    return patched(monkeypatch, module, "rebinder_for",
                   return_value=mock_of(KernelRebinder)).return_value


@pytest.fixture
def cache(monkeypatch):
    """The cache of the kernels compiles each kernel once."""
    compiled = {}
    cache = mock_of(CompilationCache)
    cache.get_or_compile.side_effect = lambda owner, key, compile_: \
        compiled[owner] if owner in compiled else compiled.setdefault(owner, compile_())
    patched(monkeypatch, module, "WeakCompilationCache", return_value=cache)
    return cache


@pytest.fixture
def made(monkeypatch):
    """The streams, the events and the buffers that the driver makes are mocks."""
    return SimpleNamespace(
        stream=patched(monkeypatch, module, "NumbaStream",
                       side_effect=lambda driver, raw: mock_of(NumbaStream, raw=raw)),
        event=patched(monkeypatch, module, "NumbaEvent",
                      side_effect=lambda driver, raw, timing: mock_of(NumbaEvent, raw=raw)),
        buffer=patched(monkeypatch, module, "NumbaBuffer"))


@pytest.fixture
def limitations():
    return mock_of(Limitations)


@pytest.fixture
def driver(numba, rebinder, cache, made, limitations):
    return NumbaDriver(mock_of(NumbaDevice, index=1), numba, limitations)


def test_each_operation_runs_in_the_context_of_its_gpu(driver, numba):
    numba.log.clear()
    driver.synchronize()
    numba.synchronize.assert_called_once_with()
    assert numba.log == [1, "enter"]


def test_a_module_without_gpus_has_a_single_context(rebinder, cache, made):
    cuda = Mock(spec=["default_stream", "synchronize"])
    NumbaDriver(mock_of(NumbaDevice, index=0), cuda).synchronize()
    cuda.synchronize.assert_called_once_with()


def test_the_streams_are_those_of_numba(driver, numba, made):
    assert driver.default_stream.raw is numba.default_stream.return_value
    assert driver.create_stream().raw is numba.stream.return_value
    assert [c.args[0] for c in made.stream.call_args_list] == [driver, driver]


def test_the_events_are_those_of_numba(driver, numba, made):
    assert driver.create_event(timing=False).raw is numba.event.return_value
    numba.event.assert_called_once_with(timing=False)
    made.event.assert_called_once_with(driver, numba.event.return_value, False)


def test_the_simulator_of_numba_creates_its_events_without_argument(driver, numba):
    def event(**options):
        if options:
            raise TypeError("event() takes no keyword arguments")
        return "event"
    numba.event.side_effect = event
    assert driver.create_event().raw == "event"


def test_a_buffer_is_an_array_of_bytes_of_numba(driver, numba, made):
    assert driver.allocate(16) is made.buffer.return_value
    numba.device_array.assert_called_once_with(16, dtype=np.uint8)
    made.buffer.assert_called_once_with(numba.device_array.return_value, driver.activated)


@pytest.fixture
def kernel():
    return mock_of(KernelSpec)


def launch(driver, kernel, args=()):
    config = mock_of(LaunchConfig, griddim=dims(4, 1, 1), blockdim=dims(32, 1, 1),
                     stream=0, sharedmem=64)
    driver.launch(kernel, config, list(args))


def test_a_kernel_is_compiled_once_after_its_limitations_are_checked(driver, kernel, rebinder,
                                                                     limitations, cache):
    launch(driver, kernel)
    launch(driver, kernel)
    limitations.check.assert_called_once_with(kernel)
    rebinder.kernel.assert_called_once_with(kernel)
    cache.get_or_compile.assert_called_with(kernel, "kernel", ANY)


def test_a_kernel_beyond_the_limitations_is_not_compiled(driver, kernel, rebinder, limitations):
    limitations.check.side_effect = CompilationError("not supported")
    with pytest.raises(CompilationError):
        launch(driver, kernel)
    rebinder.kernel.assert_not_called()


def test_a_launch_passes_the_typed_views_of_the_arrays(driver, kernel, rebinder):
    buffer = mock_of(NumbaBuffer)
    array = mock_of(DeviceArray, driver=driver, buffer=buffer)
    launch(driver, kernel, (array, 3))
    dispatcher = rebinder.kernel.return_value
    dispatcher.__getitem__.assert_called_once_with(((4, 1, 1), (32, 1, 1),
                                                    driver.default_stream.raw, 64))
    dispatcher.__getitem__.return_value.assert_called_once_with(
        buffer.typed.return_value, 3)
    buffer.typed.assert_called_once_with(array)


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


@pytest.fixture
def owner():
    """Mock of the driver of the streams, events and buffers: its default stream is
    ``stream``."""
    owner = mock_of(NumbaDriver)
    owner.activated.side_effect = nullcontext
    owner.resolve_stream.return_value = mock_of(NumbaStream, raw="stream")
    return owner


def test_a_stream_synchronizes_its_numba_stream_in_the_context_of_its_gpu(owner):
    raw = Mock(name="stream")
    stream = NumbaStream(owner, raw)
    stream.synchronize()
    raw.synchronize.assert_called_once_with()
    owner.activated.assert_called_once_with()
    assert stream.driver is owner


def test_an_event_is_recorded_synchronized_and_waited_for_on_numba(owner):
    event = NumbaEvent(owner, Mock(name="event"), False)
    event.record()
    event.raw.record.assert_called_once_with("stream")
    event.synchronize()
    event.raw.synchronize.assert_called_once_with()
    event.wait()
    event.raw.wait.assert_called_once_with("stream")
    assert owner.activated.call_count == 3


def test_an_event_is_done_when_numba_says_so(owner):
    event = NumbaEvent(owner, Mock(name="event"), True)
    event.raw.query.return_value = 0
    assert event.query() is False


def test_an_event_without_query_is_done_once_recorded(owner):
    event = NumbaEvent(owner, Mock(spec=["record"]), True)
    assert event.query() is False
    event.record()
    assert event.query() is True


def test_the_elapsed_time_is_measured_by_numba(owner):
    start, end = NumbaEvent(owner, Mock(name="start"), True), NumbaEvent(owner, Mock(), True)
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


def test_the_copies_of_a_buffer_are_made_on_their_stream():
    stream = mock_of(NumbaStream, raw="stream")
    activated = Mock(side_effect=nullcontext)
    buffer, other = NumbaBuffer(Raw(8), activated), NumbaBuffer(Raw(4, name="other"), activated)
    assert buffer.nbytes == 8
    buffer.write(np.zeros(2, np.uint8), stream)
    buffer.read(np.zeros(3, np.uint8), stream)
    buffer.copy_from(other, stream)
    assert buffer.raw.log == [("raw[:2]", "to device", "data", "stream"),
                              ("raw[:3]", "to host", "stream"),
                              ("raw[:4]", "to device", "other", "stream")]
    assert activated.call_count == 3


@pytest.mark.parametrize("nbytes, name", [(8, "raw"), (4, "raw[:4]")])
def test_a_typed_view_covers_the_bytes_of_the_array(nbytes, name):
    buffer = NumbaBuffer(Raw(8), nullcontext)
    array = mock_of(DeviceArray, nbytes=nbytes, dtype=np.dtype(np.float32), shape=(nbytes // 4,))
    buffer.typed(array)
    assert buffer.raw.log == [(name, "view", np.dtype(np.float32)),
                              (name, "reshape", (nbytes // 4,))]
