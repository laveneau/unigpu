"""Metal backend tested without a Mac or an iPad.

The same fake GPU is presented with the conventions of PyObjC (macOS) and
with those of the ctypes bridges (rubicon-objc, Pythonista's objc_util):
each driver test runs with every bridge.
"""

import sys

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends import metal as mtl
from unigpu.backends.metal.bridge import (CtypesRuntime, ObjCRuntime, describe_error,
                                         size_tuple)
from unigpu.core.launch import LaunchParameters
from unigpu.core.options import JitSettings
from unigpu.core.provider import BackendUnavailableError
from unigpu.errors import CompilationError, DeviceMemoryError, LaunchError, UnigpuError

from fakes.metal import FakeMetalModule, FakeMTLDevice
from fakes.objc_ctypes import Skin, ctypes_api

from unit.mocks import realizes

BLOCK = 32


@gpu.jit
def reverse(a, out, factor):
    buffer = gpu.shared.array(0, gpu.float32)
    t = gpu.threadIdx.x
    buffer[t] = a[gpu.grid(1)] * factor
    gpu.syncthreads()
    out[gpu.grid(1)] = buffer[BLOCK - 1 - t]


def make_bridge(kind, devices, *, copy_all=True):
    if kind == "pyobjc":
        return mtl.PyObjCBridge(FakeMetalModule(devices, copy_all=copy_all))
    api = ctypes_api(devices, copy_all=copy_all, properties=kind == "rubicon-proprietes")
    return mtl.CtypesBridge(CtypesRuntime("fake ctypes", api.objc_class, api.objc_instance),
                            api.symbols)


def inner(value):
    """Underlying fake object (without the ctypes skin)."""
    return object.__getattribute__(value, "_inner") if isinstance(value, Skin) else value


@pytest.fixture(params=["pyobjc", "ctypes", "rubicon-proprietes"])
def bridge_kind(request):
    """PyObjC; ctypes bridge; ctypes bridge where every message without arguments is a
    property (rubicon-objc on iPad: ``buffer.contents`` is already the address)."""
    return request.param


@pytest.fixture
def metal_device():
    return FakeMTLDevice()


@pytest.fixture
def driver(bridge_kind, metal_device):
    provider = mtl.MetalProvider(lambda: make_bridge(bridge_kind, [metal_device]))
    return provider.get_platforms()[0].get_devices()[0].create_driver()


class TestBridgeLoading:
    def test_outside_apple_systems(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(mtl.platform, "system", lambda: "Linux")
        with pytest.raises(BackendUnavailableError, match="Apple"):
            mtl.load_bridge()

    def test_ipad_apps_reporting_their_system_differently(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "unknown")
        monkeypatch.setattr(mtl.platform, "system", lambda: "iPadOS")
        assert mtl.is_apple_platform()

    @pytest.mark.parametrize("platform_name", ["darwin", "ios"])
    def test_first_available_bridge_wins(self, monkeypatch, platform_name):
        monkeypatch.setattr(sys, "platform", platform_name)

        def missing():
            raise ImportError("missing")

        chosen = make_bridge("pyobjc", [FakeMTLDevice()])
        assert mtl.load_bridge([missing, lambda: chosen]) is chosen

    def test_no_objective_c_library(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")

        def missing(module):
            def factory():
                raise ImportError(f"No module named {module!r}")
            return factory

        with pytest.raises(BackendUnavailableError, match="rubicon-objc") as error:
            mtl.load_bridge([missing("Metal"), missing("_ctypes")])
        # each reason is given: here, rubicon-objc is there but Python has no ctypes
        assert "No module named 'Metal'; No module named '_ctypes'" in str(error.value)

    def test_real_factories_without_the_libraries(self, monkeypatch):
        for module in ("Metal", "rubicon", "rubicon.objc", "objc_util"):
            monkeypatch.setitem(sys.modules, module, None)
        for factory in mtl.BRIDGE_FACTORIES:
            with pytest.raises(ImportError):
                factory()


@pytest.mark.parametrize("system, release, machine, mac_release, expected", [
    ("iPadOS", "18.1", "arm64", "", "iPadOS 18.1"),         # Python ≥ 3.13 for iOS
    ("Darwin", "24.1.0", "iPad16,3", "18.1", "iPadOS 18.1"),  # Pythonista, Code App…
    ("Darwin", "24.1.0", "iPhone17,1", "", "iOS"),
    ("Darwin", "24.1.0", "arm64", "15.1", "macOS 15.1"),
    ("Linux", "6.1", "x86_64", "", "Linux-6.1"),
])
def test_system_version(monkeypatch, system, release, machine, mac_release, expected):
    from unigpu.backends.metal import driver as metal_driver
    for name, value in (("system", system), ("release", release), ("machine", machine),
                        ("mac_ver", (mac_release, ("", "", ""), "")),
                        ("platform", f"{system}-{release}")):
        monkeypatch.setattr(metal_driver.platform, name, lambda value=value: value)
    assert metal_driver._system_version() == expected


def test_discovery(bridge_kind, metal_device):
    bridge = make_bridge(bridge_kind, [metal_device])
    platform = mtl.MetalProvider(lambda: bridge).get_platforms()[0]
    (device,) = platform.get_devices()
    info = device.info
    assert platform.name == "Apple Metal" and bridge.name in platform.version
    assert info.name == "Apple M-Test" and info.max_threads_per_block == 1024
    assert info.shared_memory_per_block == 32768 and info.global_memory == 8 << 30
    assert not info.supports_float64 and info.device_type is gpu.DeviceType.GPU


def test_discovery_without_copy_all_devices(bridge_kind, metal_device):
    bridge = make_bridge(bridge_kind, [metal_device], copy_all=False)
    assert len(mtl.MetalProvider(lambda: bridge).get_platforms()[0].get_devices()) == 1
    empty = make_bridge(bridge_kind, [], copy_all=False)
    assert mtl.MetalProvider(lambda: empty).get_platforms()[0].get_devices() == []


def test_working_set_may_be_missing(bridge_kind):
    class OldDevice(FakeMTLDevice):
        def __getattribute__(self, name):
            if name == "recommendedMaxWorkingSetSize":
                raise AttributeError(name)
            return super().__getattribute__(name)

    bridge = make_bridge(bridge_kind, [OldDevice()])
    device = mtl.MetalProvider(lambda: bridge).get_platforms()[0].get_devices()[0]
    assert device.info.global_memory == 0


def test_struct_properties_may_be_unreadable(bridge_kind):
    class StructlessDevice(FakeMTLDevice):
        def maxThreadsPerThreadgroup(self):
            raise TypeError("unhandled return type: {MTLSize=QQQ}")

    bridge = make_bridge(bridge_kind, [StructlessDevice()])
    device = mtl.MetalProvider(lambda: bridge).get_platforms()[0].get_devices()[0]
    assert device.info.max_block_dims == (1024, 1024, 1024)


def test_memory_round_trip(driver):
    array = driver.to_device(np.arange(6, dtype=np.float32))
    np.testing.assert_array_equal(array.copy_to_host(), np.arange(6))
    copy = driver.device_array(6, np.float32)
    copy.copy_to_device(array)
    np.testing.assert_array_equal(copy.copy_to_host(), np.arange(6))


def test_allocation_failure(driver, metal_device, monkeypatch):
    monkeypatch.setattr(metal_device, "newBufferWithLength_options_", lambda n, o: None)
    with pytest.raises(DeviceMemoryError, match="not enough memory"):
        driver.allocate(16)


def test_buffers_larger_than_metal_allows_are_refused(driver, metal_device):
    assert driver.device.info.max_allocation == metal_device.maxBufferLength()
    with pytest.raises(MemoryError, match=r"6\.0 GiB .* at most 4\.0 GiB per array"):
        driver.allocate(6 << 30)  # MemoryError: DeviceMemoryError derives from it


def test_launch_binds_buffers_bytes_and_threadgroup_memory(driver, metal_device):
    a = driver.to_device(np.arange(64, dtype=np.float32))
    out = driver.device_array(64, np.float32)
    config = LaunchParameters.create((2, BLOCK), sharedmem=BLOCK * 4 + 2)
    driver.launch(reverse, config, [a, out, np.float32(2)])
    source = metal_device.compiled[0]
    assert "kernel void reverse(" in source and "[[threadgroup(0)]]" in source
    log = metal_device.log
    assert ("buffer", 0, inner(a.buffer.handle)) in log
    assert ("buffer", 2, inner(out.buffer.handle)) in log
    assert ("bytes", 1, np.int32(64).tobytes(), 4) in log
    assert ("bytes", 4, np.float32(2).tobytes(), 4) in log
    assert ("threadgroup", 0, 144) in log            # rounded up to 16 bytes
    assert ("bytes", 5, np.int32(130).tobytes(), 4) in log
    assert ("dispatch", (2, 1, 1), (BLOCK, 1, 1)) in log
    command_buffer = metal_device.queues[0].command_buffers[0]
    assert command_buffer.committed and not command_buffer.completed
    driver.synchronize()
    assert command_buffer.completed


def test_build_options_and_errors(driver, metal_device):
    from unigpu.compiler.interface import ProgramSource
    program = ProgramSource("kernel void k() {}", "k", (), ())
    driver._build(program, JitSettings(fastmath=True))
    assert metal_device.compile_options[-1].fast_math is True
    metal_device.compile_error = "syntax error"
    with pytest.raises(CompilationError, match="syntax error"):
        driver._build(program, JitSettings())
    metal_device.compile_error = None
    metal_device.pipeline_error = "pipeline impossible"
    with pytest.raises(CompilationError, match="pipeline impossible"):
        driver._build(program, JitSettings())


def test_pipeline_limits(driver, metal_device):
    a = driver.to_device(np.zeros(64, np.float32))
    metal_device.pipeline_max_threads = 16
    with pytest.raises(LaunchError, match="at most 16"):
        driver.launch(reverse, LaunchParameters.create((2, BLOCK)), [a, a, np.float32(1)])
    metal_device.pipeline_max_threads = 1024
    metal_device.pipeline_static_memory = 32768
    other = gpu.jit(reverse.py_func)
    with pytest.raises(LaunchError, match="not enough threadgroup memory"):
        driver.launch(other, LaunchParameters.create((2, BLOCK), sharedmem=16),
                      [a, a, np.float32(1)])


def test_too_many_buffers(driver):
    from unigpu.backends.translated import BoundLaunch, SlotValue
    from unigpu.backends.translation import BuiltProgram
    from unigpu.compiler.interface import DriverSlot, SlotKind

    class Pipeline:
        def maxTotalThreadsPerThreadgroup(self):
            return 1024

        def staticThreadgroupMemoryLength(self):
            return 0

    arguments = [SlotValue(DriverSlot(SlotKind.SHAPE, i), np.int32(1)) for i in range(40)]
    with pytest.raises(LaunchError, match="too many arguments"):
        driver._check_pipeline_limits(BoundLaunch(BuiltProgram(None, Pipeline()),
                                                  LaunchParameters.create((1, 1)), arguments))


def test_execution_errors_are_reported(driver, metal_device):
    a = driver.to_device(np.zeros(64, np.float32))
    metal_device.execution_failure = "GPU page fault"
    stream = driver.create_stream()
    driver.launch(reverse, LaunchParameters.create((2, BLOCK), stream=stream, sharedmem=BLOCK * 4),
                  [a, a, np.float32(1)])
    with pytest.raises(UnigpuError, match="page fault"):
        stream.synchronize()


def test_events_are_host_timestamps(driver):
    start, end = driver.create_event(), driver.create_event()
    start.record()
    end.record()
    assert start.elapsed_time(end) >= 0


def test_float64_is_refused(driver):
    with pytest.raises(gpu.TranslationError, match="float64"):
        driver.inspect(reverse, [np.zeros(4), np.zeros(4), 1.0])


def test_bridge_helpers():
    from types import SimpleNamespace
    assert size_tuple(SimpleNamespace(width=1, height=2, depth=3)) == (1, 2, 3)
    assert describe_error(None) is None
    assert mtl.objc_property(SimpleNamespace(count=3), "count") == 3
    assert mtl.objc_property(SimpleNamespace(count=lambda: 4), "count") == 4


def test_array_length():
    from types import SimpleNamespace

    from unigpu.backends.metal.bridge import array_length
    # rubicon-objc: an NSArray is a Python list, "count" is list.count(value)
    assert array_length(["gpu0", "gpu1"]) == 2
    # objc_util: no len(), the count property is an Objective-C method
    assert array_length(SimpleNamespace(count=lambda: 3)) == 3


def test_rubicon_and_pythonista_bridges_are_built_from_their_modules(monkeypatch):
    import ctypes
    import types

    api = ctypes_api([FakeMTLDevice()])
    rubicon = types.ModuleType("rubicon")
    objc = types.ModuleType("rubicon.objc")
    runtime = types.ModuleType("rubicon.objc.runtime")
    objc.ObjCClass, objc.ObjCInstance = api.objc_class, api.objc_instance
    runtime.load_library = lambda name: api.symbols
    runtime.objc_id = ctypes.c_void_p
    monkeypatch.setitem(sys.modules, "rubicon", rubicon)
    monkeypatch.setitem(sys.modules, "rubicon.objc", objc)
    monkeypatch.setitem(sys.modules, "rubicon.objc.runtime", runtime)
    bridge = mtl.rubicon_bridge()
    assert bridge.name == "rubicon-objc" and len(bridge.devices()) == 1

    loaded = []
    objc_util = types.ModuleType("objc_util")
    objc_util.load_framework = loaded.append
    objc_util.ObjCClass, objc_util.ObjCInstance = api.objc_class, api.objc_instance
    objc_util.c = api.symbols
    monkeypatch.setitem(sys.modules, "objc_util", objc_util)
    bridge = mtl.pythonista_bridge()
    assert "Pythonista" in bridge.name and loaded == ["Metal"]
    assert len(bridge.devices()) == 1


def test_the_runtime_of_a_ctypes_library_realizes_its_interface():
    assert realizes(CtypesRuntime, ObjCRuntime)
