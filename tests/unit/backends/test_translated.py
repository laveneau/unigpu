"""Foundation of the translated backends: argument binding, cache, order of streams."""

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.sim.driver import SimBuffer, SimStream
from unigpu.backends.translated import BoundArgument, TranslatingDriver, bind_arguments
from unigpu.compiler import types as T
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.interface import ParamSlot, SlotKind
from unigpu.core.device import DeviceType
from unigpu.core.launch import LaunchConfig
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
        super().__init__(device)
        self.dialect = OpenCLDialect(T.FLOAT64)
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

    def _enqueue(self, compiled, config, stream, arguments):
        self.log.append(("enqueue", stream.name, [a.slot.kind.value for a in arguments]))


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
    slots = [ParamSlot(SlotKind.BUFFER, 0, 0), ParamSlot(SlotKind.SHAPE, 1, 0, 1),
             ParamSlot(SlotKind.SCALAR, 2, 1, dtype=np.dtype(np.int32)),
             ParamSlot(SlotKind.DYNAMIC_SHARED, 3), ParamSlot(SlotKind.DYNAMIC_SHARED_SIZE, 4)]

    class Array:
        shape = (3, 7)
        buffer = "buffer"

    bound = bind_arguments(slots, [Array(), True], sharedmem=64)
    assert [b.value for b in bound] == ["buffer", 7, 1, 64, 64]
    assert isinstance(bound[1].value, np.int32) and isinstance(bound[2].value, np.int32)
    assert isinstance(bound[0], BoundArgument)


def test_compilation_is_cached_per_types(driver):
    array = driver.device_array(8, np.float32)
    config = LaunchConfig.create(1, 8)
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
    driver.launch(zero_fill, LaunchConfig.create(1, 8), [array, 8])  # compilation
    driver.log.clear()
    driver.launch(zero_fill, LaunchConfig.create(1, 8, stream=first), [array, 8])
    assert driver.log[0] == ("sync", "default")  # a stream waits for the default stream
    driver.log.clear()
    driver.launch(zero_fill, LaunchConfig.create(1, 8), [array, 8])
    synced = {entry[1] for entry in driver.log if entry[0] == "sync"}
    assert synced == {first.name, second.name}  # the default stream waits for the others
    driver.log.clear()
    driver.synchronize()
    assert {e[1] for e in driver.log} == {first.name, second.name, "default"}
