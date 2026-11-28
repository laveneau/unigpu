"""Foundation of the translated backends: argument binding, cache, order of streams."""

from unittest import mock

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.sim.driver import SimBuffer, SimStream
from unigpu.backends.translated import (BoundArgument, BoundLaunch, KernelLaunch,
                                        TranslatingDriver, bind_arguments)
from unigpu.backends.translation import BuiltProgram, CachedTranslation, KernelTranslation
from unigpu.compiler import translate
from unigpu.compiler import types as T
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.interface import DriverSlot, SlotKind, TranslatedProgram
from unigpu.core.cache import WeakCompilationCache
from unigpu.core.device import Device, DeviceType
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig, LaunchParameters
from unigpu.core.streams import HostTimestampEvent, Stream

from fakes.platforms import FakePlatform

from ..mocks import mock_of, realization_of, realizes


class RecordingStream(SimStream):
    def __init__(self, driver, log, name):
        super().__init__(driver)
        self.log, self.name = log, name

    def synchronize(self):
        self.log.append(("sync", self.name))


class RecordingDriver(TranslatingDriver):
    """Fake translated driver: records compilations and submissions."""

    def __init__(self, device):
        super().__init__(device, CachedTranslation(OpenCLDialect(T.FLOAT64), translate,
                                                   WeakCompilationCache()))
        self.log = []
        self._default = RecordingStream(self, self.log, "default")

    def allocate(self, nbytes):
        return SimBuffer(nbytes)

    @property
    def default_stream(self):
        return self._default

    def create_stream(self):
        return self.register_stream(RecordingStream(self, self.log, f"stream{len(self.log)}"))

    def create_event(self, timing=True):
        return HostTimestampEvent(self, timing)

    def _build(self, program, options):
        self.log.append(("build", program.kernel_name, options.fastmath))
        return "handle"

    def _enqueue(self, launch, stream):
        self.log.append(("enqueue", stream.name,
                         [a.slot.kind.value for a in launch.arguments]))


@pytest.fixture
def driver():
    device = FakePlatform("fake", 0, [DeviceType.GPU]).get_devices()[0]
    return RecordingDriver(device)


@gpu.jit(fastmath=True)
def zero_fill(a, n):
    i = gpu.grid(1)
    if i < n:
        a[i] = 0


def test_bind_arguments():
    slots = [DriverSlot(SlotKind.BUFFER, 0, 0), DriverSlot(SlotKind.SHAPE, 1, 0, 1),
             DriverSlot(SlotKind.SCALAR, 2, 1, dtype=np.dtype(np.int32)),
             DriverSlot(SlotKind.DYNAMIC_SHARED, 3), DriverSlot(SlotKind.DYNAMIC_SHARED_SIZE, 4)]

    class Array:
        shape = (3, 7)
        buffer = "buffer"

    bound = bind_arguments(slots, [Array(), True], sharedmem=64)
    assert [b.value for b in bound] == ["buffer", 7, 1, 64, 64]
    assert isinstance(bound[1].value, np.int32) and isinstance(bound[2].value, np.int32)
    assert isinstance(bound[0], BoundArgument)


def test_compilation_is_cached_per_types(driver):
    array = driver.device_array(8, np.float32)
    config = LaunchParameters.create((1, 8))
    driver.launch(zero_fill, config, [array, 8])
    driver.launch(zero_fill, config, [array, 4])
    driver.launch(zero_fill, config, [array, np.int32(4)])
    builds = [entry for entry in driver.log if entry[0] == "build"]
    assert builds == [("build", "zero_fill", True), ("build", "zero_fill", True)]
    assert driver.log[1] == ("enqueue", "default", ["buffer", "shape", "scalar"])
    assert "__kernel void zero_fill" in driver.inspect(zero_fill, [array, 8])


def test_default_stream_semantics(driver):
    array = driver.device_array(8, np.float32)
    first, second = driver.create_stream(), driver.create_stream()
    driver.launch(zero_fill, LaunchParameters.create((1, 8)), [array, 8])  # compilation
    driver.log.clear()
    driver.launch(zero_fill, LaunchParameters.create((1, 8), stream=first), [array, 8])
    assert driver.log[0] == ("sync", "default")  # a stream waits for the default stream
    driver.log.clear()
    driver.launch(zero_fill, LaunchParameters.create((1, 8)), [array, 8])
    synced = {entry[1] for entry in driver.log if entry[0] == "sync"}
    assert synced == {first.name, second.name}  # the default stream waits for the others
    driver.log.clear()
    driver.synchronize()
    assert {e[1] for e in driver.log} == {first.name, second.name, "default"}


class TestTranslatingDriver:
    """Unit: the device, the translation, the kernel and the streams are mocked."""

    @pytest.fixture
    def translation(self):
        return mock_of(KernelTranslation)

    @pytest.fixture
    def stream(self):
        return mock_of(Stream)

    @pytest.fixture
    def unit(self, translation, stream):
        return realization_of(TranslatingDriver, mock_of(Device), translation,
                              properties={"default_stream": stream})

    @pytest.fixture
    def kernel(self):
        return mock_of(KernelSpec, options="options")

    def test_inspect_gives_the_source_of_the_translation(self, unit, translation, kernel):
        translation.source.return_value = "source"
        assert unit.inspect(kernel, ["args"]) == "source"
        translation.source.assert_called_once_with(kernel, ["args"])

    def test_launch_enqueues_the_compiled_program_on_the_stream(
            self, unit, translation, stream, kernel):
        compiled = BuiltProgram(mock_of(TranslatedProgram, slots=()), "handle")
        translation.compiled.return_value = compiled
        config = mock_of(LaunchConfig, stream=0, sharedmem=0)
        unit.launch(kernel, config, ["args"])
        translation.compiled.assert_called_once_with(kernel, ["args"], mock.ANY)
        unit._enqueue.assert_called_once_with(BoundLaunch(compiled, config, []), stream)

    def test_the_driver_builds_the_programs_with_the_options_of_the_kernel(
            self, unit, translation, kernel):
        translation.compiled.return_value = BuiltProgram(
            mock_of(TranslatedProgram, slots=()), "handle")
        unit.launch(kernel, mock_of(LaunchConfig, stream=0, sharedmem=0), [])
        build = translation.compiled.call_args.args[2]
        unit._build.return_value = "built"
        assert build("program") == "built"
        unit._build.assert_called_once_with("program", "options")


def test_a_bound_launch_realizes_a_kernel_launch():
    assert realizes(BoundLaunch, KernelLaunch)
