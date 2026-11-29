"""Contract of the drivers: what the devices, the arrays, the streams, the events and the
kernels may expect of every backend (Liskov substitution), checked on each realization, for the
memory, the streams and the launches. The devices, the kernels, their translations and the
libraries of the backends are replaced by mocks and fakes: the commands of the fake queues
complete only when waited for."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import MetalDriver
from unigpu.backends.numba_backend import driver as numba_module
from unigpu.backends.numba_backend.driver import NumbaDriver
from unigpu.backends.numba_backend.rebinding import KernelRebinder
from unigpu.backends.opencl import OpenCLDriver
from unigpu.backends.sim.driver import SimDriver
from unigpu.backends.sim.executor import GridRunner
from unigpu.backends.translation import CompiledProgram, KernelTranslation
from unigpu.compiler.interface import ParamSlot, SlotKind, TranslatedProgram
from unigpu.core.driver import Driver, KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import Buffer
from unigpu.core.options import JitOptions
from unigpu.core.streams import Event, Stream
from unigpu.errors import UnigpuError

from fakes.libraries import Command, FakeNumba, FakeOpenCL, NumbaDispatcher, Queue
from unit.mocks import mock_of, patched, realizes

GRID, BLOCK, SHARED = (4, 2, 1), (8, 1, 1), 64


def device(**attributes):
    """Fake device: its key, its name, its limits and its allocation check."""
    return SimpleNamespace(key="gpu:1", name="gpu", index=0, check_allocation=Mock(),
                           info=SimpleNamespace(shared_memory_per_block=1024), **attributes)


def kernel_function(array, value):
    """Kernel of the launches."""


def kernel():
    return mock_of(KernelSpec, py_func=kernel_function,
                   options=mock_of(JitOptions, fastmath=False))


def config(stream):
    return mock_of(LaunchConfig, griddim=GRID, blockdim=BLOCK, stream=stream, sharedmem=SHARED,
                   threads_per_block=8)


def translation():
    """Mock of the translation of :func:`kernel_function`: built by the driver at each
    launch; its parameters are an array, an ``int32`` and the dynamic shared memory."""
    slots = (mock_of(ParamSlot, kind=SlotKind.BUFFER, binding=0, arg_index=0),
             mock_of(ParamSlot, kind=SlotKind.SCALAR, binding=1, arg_index=1,
                     dtype=np.dtype(np.int32)),
             mock_of(ParamSlot, kind=SlotKind.DYNAMIC_SHARED, binding=0))
    program = mock_of(TranslatedProgram, slots=slots, source="source", kernel_name="kernel",
                      build_options=())
    translated = mock_of(KernelTranslation)
    translated.source.return_value = program.source
    translated.compiled.side_effect = lambda kernel, args, build: \
        mock_of(CompiledProgram, program=program, handle=build(program))
    return translated


class DriverContract:
    """What every driver guarantees; a realization creates drivers, and tells what their
    libraries were given."""

    realization: type
    code: str  #: text found in the code of :func:`kernel_function`

    def driver(self):
        raise NotImplementedError

    def commands(self, stream):
        """The commands that the library was given on ``stream``."""
        raise NotImplementedError

    def is_memory_of(self, array, value):
        """Is ``value``, given to the library, the memory of ``array``?"""
        raise NotImplementedError

    def launched(self, stream):
        """The command of a kernel launched on ``stream``."""
        driver = stream.driver
        driver.launch(kernel(), config(stream), [driver.device_array(4, np.float32), 5])
        return self.commands(stream)[-1]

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
        commands = [self.launched(driver.default_stream), self.launched(kept),
                    self.launched(driver.create_stream())]  # a stream the user dropped
        driver.synchronize()
        assert all(command.completed for command in commands)

    def test_a_kernel_is_launched_with_its_configuration_and_its_arguments(self):
        driver = self.driver()
        array = driver.device_array(4, np.float32)
        driver.launch(kernel(), config(0), [array, 5])
        (command,) = self.commands(driver.default_stream)
        memory, value = command.values
        assert (command.griddim, command.blockdim, command.sharedmem) == (GRID, BLOCK, SHARED)
        assert self.is_memory_of(array, memory) and value == 5

    @pytest.mark.parametrize("value", [0, None])
    def test_zero_or_none_launches_on_the_default_stream(self, value):
        driver = self.driver()
        driver.launch(kernel(), config(value), [driver.device_array(4, np.float32), 5])
        assert len(self.commands(driver.default_stream)) == 1

    def test_synchronizing_a_stream_waits_for_the_kernels_launched_on_it(self):
        stream = self.driver().create_stream()
        command = self.launched(stream)
        stream.synchronize()
        assert command.completed

    def test_nothing_is_launched_on_the_streams_of_another_driver(self):
        driver, foreign = self.driver(), self.driver().create_stream()
        array = driver.device_array(4, np.float32)
        with pytest.raises(UnigpuError, match="does not belong"):
            driver.launch(kernel(), config(foreign), [array, 5])
        assert not self.commands(driver.default_stream) and not self.commands(foreign)

    def test_inspecting_a_kernel_gives_its_code_without_launching_it(self):
        driver = self.driver()
        code = driver.inspect(kernel(), [driver.device_array(4, np.float32), 5])
        assert isinstance(code, str) and self.code in code
        assert not self.commands(driver.default_stream)


class TestSimDriver(DriverContract):
    realization = SimDriver
    code = "def kernel_function(array, value):"

    def driver(self):
        commands = []

        def run(function, config, values):
            commands.append(Command(config.griddim, config.blockdim, config.sharedmem, values))
            commands[-1].completed = True  # the simulator runs the kernels at once

        runner = mock_of(GridRunner)
        runner.run.side_effect = run
        return SimDriver(device(commands=commands), runner)

    def commands(self, stream):
        return stream.driver.device.commands

    def is_memory_of(self, array, value):
        return np.shares_memory(value, array.buffer.data)


class TranslatingDriverContract(DriverContract):
    """The drivers of the translated backends are given the source and the buffers."""

    code = "source"

    def commands(self, stream):
        return stream.queue.commands

    def is_memory_of(self, array, value):
        return value is array.buffer.handle


class TestOpenCLDriver(TranslatingDriverContract):
    realization = OpenCLDriver

    def driver(self):
        return OpenCLDriver(device(cl_device="cl-device"), FakeOpenCL, translation())


class TestMetalDriver(TranslatingDriverContract):
    realization = MetalDriver

    def driver(self):
        mtl_device = SimpleNamespace(
            newCommandQueue=Queue,
            newBufferWithLength_options_=lambda length, mode: SimpleNamespace(length=length))
        bridge = mock_of(ObjCBridge)
        bridge.size.side_effect = lambda *size: size
        bridge.new_library.return_value = (Mock(name="library"), None)
        bridge.new_pipeline.return_value = (SimpleNamespace(
            maxTotalThreadsPerThreadgroup=256, staticThreadgroupMemoryLength=0), None)
        return MetalDriver(device(mtl_device=mtl_device), bridge, translation())


class TestNumbaDriver(DriverContract):
    realization = NumbaDriver
    code = "ptx"

    @pytest.fixture(autouse=True)
    def numba(self, monkeypatch):
        """numba gives the types of the arguments; the kernels are rewritten by a mock."""
        rebinder = mock_of(KernelRebinder)
        rebinder.kernel.return_value = NumbaDispatcher()
        patched(monkeypatch, numba_module, "rebinder_for", return_value=rebinder)
        monkeypatch.setitem(sys.modules, "numba", SimpleNamespace(typeof=type))

    def driver(self):
        return NumbaDriver(device(), FakeNumba())

    def commands(self, stream):
        return stream.raw.commands

    def is_memory_of(self, array, value):
        return np.shares_memory(value, array.buffer.raw)
