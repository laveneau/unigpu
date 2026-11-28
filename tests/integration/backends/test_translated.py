"""Foundation of the translated backends, with a recording driver: compilation cache
and order of the streams."""

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.sim.driver import SimBuffer, SimStream
from unigpu.backends.translated import TranslatingDriver
from unigpu.backends.translation import CachedTranslation
from unigpu.compiler import translate
from unigpu.compiler import types as T
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.core.cache import WeakCompilationCache
from unigpu.core.device import DeviceType
from unigpu.core.launch import LaunchParameters
from unigpu.core.streams import HostTimestampEvent

from fakes.platforms import FakePlatform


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
        self.log, self.streams = [], 0
        self._default = RecordingStream(self, self.log, "default")

    def allocate(self, nbytes):
        return SimBuffer(nbytes)

    @property
    def default_stream(self):
        return self._default

    def create_stream(self):
        self.streams += 1
        return RecordingStream(self, self.log, f"stream{self.streams}")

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


def launch_on(driver, array, stream=0):
    driver.launch(zero_fill, LaunchParameters.create((1, 8), stream=stream), [array, 8])


def test_default_stream_semantics(driver):
    array = driver.device_array(8, np.float32)
    first, second, idle = driver.create_stream(), driver.create_stream(), driver.create_stream()
    launch_on(driver, array)  # compilation
    driver.log.clear()
    launch_on(driver, array, first)
    assert driver.log[0] == ("sync", "default")  # a stream waits for the default stream
    launch_on(driver, array, second)
    driver.log.clear()
    launch_on(driver, array)
    synced = {entry[1] for entry in driver.log if entry[0] == "sync"}
    assert synced == {first.name, second.name}  # the default stream waits for the others
    launch_on(driver, array, first)
    driver.log.clear()
    driver.synchronize()
    assert driver.log == [("sync", first.name), ("sync", "default")]
    assert idle.name not in {entry[1] for entry in driver.log}


def test_a_dropped_stream_is_waited_for(driver):
    array = driver.device_array(8, np.float32)
    launch_on(driver, array, driver.create_stream())
    driver.log.clear()
    driver.synchronize()
    assert [entry[0] for entry in driver.log] == ["sync", "sync"]
