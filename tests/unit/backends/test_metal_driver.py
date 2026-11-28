"""Metal driver (unit: the device, the Objective-C bridge and the translation are
mocked; the Objective-C objects, which have no Python interface, are plain mocks)."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal import driver as metal_driver
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import (MAX_BUFFER_BINDINGS, MetalBuffer, MetalDevice,
                                          MetalDriver, MetalPlatform, MetalStream)
from unigpu.backends.translation import BuiltProgram, KernelTranslation
from unigpu.compiler.interface import DriverSlot, SlotKind, TranslatedProgram
from unigpu.core.device import DeviceSpecs, DeviceType
from unigpu.core.dims import Extent3
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import MIN_ALLOCATION
from unigpu.core.streams import HostTimestampEvent
from unigpu.errors import CompilationError, DeviceMemoryError, LaunchError, UnigpuError

from ..mocks import mock_of

INFO = DeviceSpecs(name="gpu", vendor="Apple", device_type=DeviceType.GPU, compute_units=0,
                   max_threads_per_block=1024, max_block_dims=Extent3(1024, 1024, 1024),
                   shared_memory_per_block=1000, global_memory=0, supports_float64=False)


@pytest.fixture
def mtl_device():
    return Mock(name="MTLDevice")


@pytest.fixture
def bridge():
    bridge = mock_of(ObjCBridge)
    bridge.size.side_effect = lambda *size: size
    bridge.new_library.return_value = (Mock(name="MTLLibrary"), None)
    bridge.new_pipeline.return_value = (pipeline(), None)
    return bridge


def pipeline(threads=256, static=0):
    state = Mock(name="MTLComputePipelineState")
    state.maxTotalThreadsPerThreadgroup.return_value = threads
    state.staticThreadgroupMemoryLength.return_value = static
    return state


@pytest.fixture
def translation():
    return mock_of(KernelTranslation)


@pytest.fixture
def driver(mtl_device, bridge, translation):
    device = mock_of(MetalDevice, mtl_device=mtl_device, info=INFO)
    return MetalDriver(device, bridge, translation)


def test_the_default_stream_is_a_command_queue_of_the_device(driver, mtl_device):
    assert driver.default_stream.queue is mtl_device.newCommandQueue.return_value


def test_a_stream_of_the_user_has_its_own_queue(driver, mtl_device):
    mtl_device.newCommandQueue.return_value = "queue"
    stream = driver.create_stream()
    assert isinstance(stream, MetalStream) and stream.queue == "queue"


def test_the_events_are_timestamped_by_the_host(driver):
    assert isinstance(driver.create_event(), HostTimestampEvent)


def test_a_stream_waits_for_the_command_buffers_it_submitted(driver):
    command_buffer = Mock(name="MTLCommandBuffer")
    command_buffer.error.return_value = None
    driver.default_stream.submit(command_buffer)
    command_buffer.commit.assert_called_once_with()
    driver.default_stream.synchronize()
    driver.default_stream.synchronize()
    command_buffer.waitUntilCompleted.assert_called_once_with()


def test_an_execution_error_is_reported_at_the_synchronization(driver):
    command_buffer = Mock(name="MTLCommandBuffer")
    command_buffer.error.return_value.localizedDescription.return_value = "timeout"
    driver.default_stream.submit(command_buffer)
    with pytest.raises(UnigpuError, match="Metal execution error: timeout"):
        driver.default_stream.synchronize()


def test_a_buffer_is_allocated_in_shared_storage(driver, mtl_device):
    buffer = driver.allocate(0)
    assert isinstance(buffer, MetalBuffer)
    mtl_device.newBufferWithLength_options_.assert_called_once_with(MIN_ALLOCATION, 0)
    driver.device.check_allocation.assert_called_once_with(0)


def test_a_buffer_refused_by_metal_is_an_error(driver, mtl_device):
    mtl_device.newBufferWithLength_options_.return_value = None
    with pytest.raises(DeviceMemoryError, match=r"Metal could not allocate 1\.0 KiB"):
        driver.allocate(1024)


def test_a_buffer_is_read_and_written_through_its_host_view(driver, mtl_device, bridge):
    memory = {}
    mtl_device.newBufferWithLength_options_.side_effect = lambda n, mode: n + len(memory)
    bridge.host_view.side_effect = lambda handle: memory.setdefault(handle, np.zeros(8, np.uint8))
    source, target = driver.allocate(4), driver.allocate(4)
    source.write(np.array([1, 2, 3], np.uint8), driver.default_stream)
    target.copy_from(source, driver.default_stream)
    out = np.empty(4, np.uint8)
    target.read(out, driver.default_stream)
    assert out.tolist() == [1, 2, 3, 0]


def launched(driver, translation, slots=(), args=(), **config):
    """Launch a kernel of ``slots`` with ``args``; the encoder of its command buffer."""
    program = mock_of(TranslatedProgram, kernel_name="k", source="src", slots=tuple(slots))
    translation.compiled.side_effect = lambda kernel, arguments, build: BuiltProgram(
        program, build(program))
    settings = {"griddim": Extent3(4, 1, 1), "blockdim": Extent3(32, 1, 1), "stream": 0,
                "sharedmem": 0, "threads_per_block": 32, **config}
    driver.launch(mock_of(KernelSpec, options=Mock(fastmath=True)),
                  mock_of(LaunchConfig, **settings), list(args))
    command_buffer = driver.default_stream.queue.commandBuffer.return_value
    return command_buffer.computeCommandEncoder.return_value


def test_a_kernel_is_compiled_then_its_pipeline_is_created(driver, translation, bridge,
                                                           mtl_device):
    launched(driver, translation)
    options = bridge.compile_options.return_value
    options.setFastMathEnabled_.assert_called_once_with(True)
    bridge.new_library.assert_called_once_with(mtl_device, "src", options)
    library = bridge.new_library.return_value[0]
    library.newFunctionWithName_.assert_called_once_with("k")
    bridge.new_pipeline.assert_called_once_with(mtl_device,
                                                library.newFunctionWithName_.return_value)


@pytest.mark.parametrize("failing, message", [
    ("new_library", "the Metal compiler rejected the kernel:\nsyntax"),
    ("new_pipeline", "cannot create the Metal pipeline:\n\\?"),
])
def test_a_kernel_refused_by_metal_is_a_compilation_error(driver, translation, bridge,
                                                          failing, message):
    getattr(bridge, failing).return_value = (None, "syntax" if failing == "new_library" else None)
    with pytest.raises(CompilationError, match=message):
        launched(driver, translation)


def test_the_launch_encodes_the_pipeline_the_arguments_and_the_grid(driver, translation,
                                                                    bridge):
    array = Mock(buffer=Mock(handle="handle"))
    slots = [DriverSlot(SlotKind.BUFFER, 0, arg_index=0),
             DriverSlot(SlotKind.SCALAR, 1, arg_index=1, dtype=np.dtype(np.int32)),
             DriverSlot(SlotKind.DYNAMIC_SHARED, 0)]
    encoder = launched(driver, translation, slots, (array, 7), sharedmem=20)
    encoder.setComputePipelineState_.assert_called_once_with(bridge.new_pipeline.return_value[0])
    encoder.setBuffer_offset_atIndex_.assert_called_once_with("handle", 0, 0)
    encoder.setBytes_length_atIndex_.assert_called_once_with(np.int32(7).tobytes(), 4, 1)
    encoder.setThreadgroupMemoryLength_atIndex_.assert_called_once_with(32, 0)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_.assert_called_once_with((4, 1, 1),
                                                                                (32, 1, 1))
    encoder.endEncoding.assert_called_once_with()
    driver.default_stream.queue.commandBuffer.return_value.commit.assert_called_once_with()


def test_a_block_larger_than_the_pipeline_allows_is_refused(driver, translation, bridge):
    bridge.new_pipeline.return_value = (pipeline(threads=64), None)
    with pytest.raises(LaunchError, match=r"at most 64 threads per threadgroup \(128 requested"):
        launched(driver, translation, threads_per_block=128)


def test_the_threadgroup_memory_is_limited(driver, translation, bridge):
    bridge.new_pipeline.return_value = (pipeline(static=900), None)
    with pytest.raises(LaunchError, match=r"900 \+ 200 bytes requested, 1000 available"):
        launched(driver, translation, sharedmem=200)


def test_metal_binds_a_limited_number_of_buffers(driver, translation):
    slots = [DriverSlot(SlotKind.SCALAR, i, arg_index=0, dtype=np.dtype(np.int32))
             for i in range(MAX_BUFFER_BINDINGS + 1)]
    with pytest.raises(LaunchError, match="too many arguments for Metal: 32 > 31"):
        launched(driver, translation, slots, (1,))


def device_object(**properties):
    """``MTLDevice`` whose properties are ``properties``."""
    device = Mock(spec=list(properties))
    for name, value in properties.items():
        getattr(device, name).return_value = value
    return device


def host(monkeypatch, system="Darwin", release="24.1.0", machine="arm64", mac_release="15.1"):
    """The host system, as the ``platform`` module describes it."""
    monkeypatch.setattr(metal_driver, "platform", SimpleNamespace(
        system=lambda: system, release=lambda: release, machine=lambda: machine,
        mac_ver=lambda: (mac_release, ("", "", ""), ""), platform=lambda: f"{system}-{release}"))


def test_the_characteristics_of_a_device_are_read_from_its_properties(monkeypatch):
    host(monkeypatch)
    size = Mock(width=512, height=256, depth=64)
    info = metal_driver.device_info(device_object(
        name="Apple M2", maxThreadsPerThreadgroup=size, maxThreadgroupMemoryLength=32768,
        recommendedMaxWorkingSetSize=1 << 30, maxBufferLength=1 << 28))
    assert (info.name, info.max_block_dims, info.max_threads_per_block) == \
        ("Apple M2", (512, 256, 64), 512)
    assert (info.shared_memory_per_block, info.global_memory, info.max_allocation) == \
        (32768, 1 << 30, 1 << 28)
    assert info.driver_version == "macOS 15.1" and not info.supports_float64


@pytest.mark.parametrize("system, release, machine, mac_release, expected", [
    ("iPadOS", "18.1", "arm64", "", "iPadOS 18.1"),         # Python ≥ 3.13 for iOS
    ("Darwin", "24.1.0", "iPad16,3", "18.1", "iPadOS 18.1"),  # Pythonista, Code App…
    ("Darwin", "24.1.0", "iPhone17,1", "", "iOS"),
    ("Darwin", "24.1.0", "arm64", "15.1", "macOS 15.1"),
    ("Linux", "6.1", "x86_64", "", "Linux-6.1"),
])
def test_the_driver_version_is_that_of_the_host_system(monkeypatch, system, release, machine,
                                                        mac_release, expected):
    host(monkeypatch, system, release, machine, mac_release)
    info = metal_driver.device_info(device_object(name="Apple M2",
                                                  maxThreadgroupMemoryLength=32768))
    assert info.driver_version == expected


def test_the_properties_missing_on_old_systems_have_defaults():
    info = metal_driver.device_info(device_object(
        name="Apple A12", maxThreadsPerThreadgroup=object(), maxThreadgroupMemoryLength=16384))
    assert info.max_block_dims == metal_driver.DEFAULT_THREADGROUP
    assert (info.global_memory, info.max_allocation) == (0, 0)


def test_the_platform_has_the_devices_of_its_bridge(bridge, monkeypatch):
    monkeypatch.setattr(metal_driver, "device_info", lambda mtl: INFO)
    bridge.devices.return_value = ["first", "second"]
    bridge.name = "PyObjC"
    platform = MetalPlatform(bridge)
    devices = platform.get_devices()
    assert [d.mtl_device for d in devices] == ["first", "second"]
    assert platform.version == "via PyObjC" and devices[1].index == 1


def test_a_device_drives_metal_in_its_dialect(bridge, monkeypatch):
    monkeypatch.setattr(metal_driver, "device_info", lambda mtl: INFO)
    monkeypatch.setattr(metal_driver, "translation_in", lambda dialect: ("in", dialect))
    monkeypatch.setattr(metal_driver, "MetalDriver", lambda *parts: parts)
    bridge.devices.return_value = ["mtl"]
    (device,) = MetalPlatform(bridge).get_devices()
    used_device, used_bridge, (_, dialect) = device.create_driver()
    assert (used_device, used_bridge) == (device, bridge)
    assert isinstance(dialect, metal_driver.MetalDialect)
