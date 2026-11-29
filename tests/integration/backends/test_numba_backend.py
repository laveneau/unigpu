"""CUDA/HIP backends (numba): discovery, rewriting of kernels, driver.

numba's simulator (``NUMBA_ENABLE_CUDASIM=1``, enabled by conftest) plays
the GPU; it also serves as the "numba.hip" module, to check that the ROCm
backend takes exactly the same path.
"""

import contextlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

import unigpu as gpu
from unigpu import lang
from unigpu import shared as block_memory
from unigpu import syncthreads, threadIdx
from unigpu.backends import numba_backend as nb
from unigpu.backends.numba_backend import discovery, imports
from unigpu.backends.numba_backend.discovery import NumbaPackage, PackageDescription
from unigpu.backends.numba_backend.limitations import Limitations, PackageLimitations
from unigpu.backends.numba_backend.rebinding import NamespaceRewriter
from unigpu.lang import laneid, syncwarp, warpsize
from unigpu.backends.numba_backend.simulator import (CallableScalarType, KernelContextProxy,
                                                     SimulatorPrimitive, SimulatorScalarType)
from unigpu.compiler.source import ParsedSource, SourceReader, TreeRewriter
from unigpu.core.launch import LaunchParameters
from unigpu.errors import CompilationError, UnigpuError

from helpers import requires_cuda

from unit.mocks import function_of, realizes


def cuda_module():
    return nb.import_numba_cuda()


def cuda_driver():
    return nb.cuda_provider(cuda_module).get_platforms()[0].get_devices()[0].create_driver()


def test_missing_numba_hip_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba.hip", None)  # missing, even where it is installed
    provider = nb.hip_provider()
    assert provider.get_platforms() == []
    assert "numba-hip is not installed (pip install numba-hip" in provider.unavailable_reason


def test_unavailable_gpu():
    module = SimpleNamespace(is_available=lambda: False)
    provider = nb.cuda_provider(lambda: module)
    assert provider.get_platforms() == [] and "no GPU" in provider.unavailable_reason


def test_device_info_defaults():
    raw = SimpleNamespace(id=0)
    info = nb.device_info(SimpleNamespace(), raw, "AMD")
    assert info.vendor == "AMD" and info.max_threads_per_block == nb.DEFAULT_MAX_THREADS
    assert info.global_memory == 0 and info.compute_capability is None
    raw = SimpleNamespace(id=0, name=b"Tesla", compute_capability=(8, 0),
                          MAX_THREADS_PER_BLOCK=512, get_memory_info=lambda: (1, 2048))
    info = nb.device_info(SimpleNamespace(), raw, "NVIDIA")
    assert (info.name, info.max_threads_per_block, info.global_memory,
            info.compute_capability) == ("Tesla", 512, 2048, (8, 0))


class RefusingDevice:
    """Device of a binding that refuses some attributes (HIP Python, for instance)."""

    id = 0

    def __getattr__(self, name):
        raise RuntimeError(f"hipErrorInvalidValue: {name}")


def test_device_info_survives_attributes_refused_by_the_driver():
    info = nb.device_info(SimpleNamespace(), RefusingDevice(), "AMD")
    assert info.name == "GPU 0" and info.compute_units == 0
    assert info.max_threads_per_block == nb.DEFAULT_MAX_THREADS


def test_runtime_version_fallback():
    assert discovery._runtime_version(SimpleNamespace()) == "?"
    module = SimpleNamespace(runtime=SimpleNamespace(get_version=lambda: (12, 4)))
    assert discovery._runtime_version(module) == "12.4"


def kernel_with_imported_warps(out):
    if threadIdx.x < out.size:
        out[threadIdx.x] = 100 * warpsize + laneid


def kernel_with_the_warps_of_the_module(out):
    if gpu.threadIdx.x < out.size:
        out[gpu.threadIdx.x] = 100 * lang.warpsize + lang.laneid


def kernel_synchronizing_its_warp(out):
    syncwarp()
    out[threadIdx.x] = 1


@gpu.jit(device=True)
def twice(x):
    return 2 * x


@gpu.jit(device=True)
def self_reference(x):
    return self_reference(x)


def kernel_with_imported_namespaces(out):
    cache = block_memory.array(4, gpu.float32)
    cache[threadIdx.x] = threadIdx.x + 1
    out[threadIdx.x] = cache[threadIdx.x]


def kernel_with_an_imported_barrier(out):
    out[0] = 1
    syncthreads()


def kernel_with_dynamic_shared(out):
    buffer = gpu.shared.array(0, gpu.float32)
    out[0] = buffer[0]


def kernel_with_imported_dynamic_shared(out):
    buffer = block_memory.array(shape=0, dtype=gpu.float32)
    out[0] = buffer[0]


def kernel_with_static_shared(out):
    buffer = gpu.shared.array(4, gpu.float32)
    out[0] = buffer[0]


@gpu.jit(device=True)
def dynamic_first(out):
    buffer = gpu.shared.array(0, gpu.float32)
    return buffer[0]


def kernel_calling_dynamic_shared(out):
    out[0] = dynamic_first(out)


def fake_numba(thread=0):
    """Real (not simulated) numba module: the namespaces are only its attributes."""
    return SimpleNamespace(
        threadIdx=SimpleNamespace(x=thread), grid="numba-grid", float32=np.float32, jit=None,
        shared=SimpleNamespace(array=lambda shape, dtype: np.zeros(shape, dtype)))


class TestKernelRebinder:
    def test_replacements(self):
        module = types.SimpleNamespace(threadIdx="numba-threadIdx", jit=None)
        rebinder = nb.rebinder_for(module)
        assert rebinder.replacement(gpu) is module
        assert rebinder.replacement(gpu.lang) is module
        assert rebinder.replacement(gpu.threadIdx) == "numba-threadIdx"
        assert rebinder.replacement(np) is np and rebinder.replacement(3) == 3

    def test_rebind_rewrites_globals_and_closures(self):
        position = gpu.grid

        def kernel(a):
            a[0] = position(1) + gpu.threadIdx.x

        rebinder = nb.rebinder_for(types.SimpleNamespace(grid="G", threadIdx="T", jit=None))
        rebound = rebinder.rebind(kernel)
        assert rebound.__globals__["gpu"].threadIdx == "T"
        assert rebound.__closure__[0].cell_contents == "G"
        assert rebound.__name__ == "kernel" and rebound.__qualname__ == kernel.__qualname__

    def test_namespaces_imported_on_their_own_become_attributes_of_numba(self):
        # numba types cuda.shared, never shared on its own: the source is rewritten
        module = fake_numba(thread=2)
        rebound = nb.rebinder_for(module).rebind(kernel_with_imported_namespaces)
        out = np.zeros(4, np.float32)
        rebound(out)
        assert out.tolist() == [0, 0, 3, 0]
        assert rebound.__globals__[nb.NUMBA_MODULE_NAME] is module
        assert rebound.__qualname__ == kernel_with_imported_namespaces.__qualname__
        # errors and tracebacks still point to the original source
        original = kernel_with_imported_namespaces.__code__
        assert rebound.__code__.co_filename == original.co_filename
        assert rebound.__code__.co_firstlineno == original.co_firstlineno

    def test_namespaces_of_a_closure_are_rewritten_too(self):
        index = gpu.threadIdx

        def kernel(out):
            out[index.x] = 1

        rebound = nb.rebinder_for(fake_numba(thread=1)).rebind(kernel)
        out = np.zeros(3)
        rebound(out)
        assert out.tolist() == [0, 1, 0]

    def test_stubs_imported_on_their_own_become_attributes_of_numba(self):
        # numba-hip types hip.syncthreads (a class), but not syncthreads on its own
        calls = []

        class Barrier:
            def __init__(self):
                calls.append("barrier")

        module = fake_numba()
        module.syncthreads = Barrier
        rebound = nb.rebinder_for(module).rebind(kernel_with_an_imported_barrier)
        assert rebound.__code__ is not kernel_with_an_imported_barrier.__code__
        assert rebound.__globals__[nb.NUMBA_MODULE_NAME] is module
        out = np.zeros(1)
        rebound(out)
        assert out[0] == 1 and calls == ["barrier"]

    def test_namespaces_without_source_are_explained(self):
        namespace = {"threadIdx": gpu.threadIdx}
        exec("def kernel(out):\n    out[0] = threadIdx.x\n", namespace)
        with pytest.raises(UnigpuError, match=r"rewrite threadIdx.*write gpu\.threadIdx"):
            nb.rebinder_for(fake_numba()).rebind(namespace["kernel"])

    def test_numba_simulator_keeps_the_namespaces_on_their_own(self):
        rebinder = nb.rebinder_for(SimpleNamespace(FakeCUDAKernel=object, jit=None))
        rebound = rebinder.rebind(kernel_with_imported_namespaces)
        assert isinstance(rebound.__globals__["threadIdx"], nb.SimulatorPrimitive)
        assert rebound.__code__ is kernel_with_imported_namespaces.__code__

    def test_device_functions_are_compiled_once(self):
        compiled = []

        def jit(*args, **kwargs):
            def decorate(function):
                compiled.append((args, kwargs, function.__name__))
                return function
            return decorate

        rebinder = nb.rebinder_for(types.SimpleNamespace(jit=jit))
        first = rebinder.replacement(twice)
        assert rebinder.replacement(twice) is first
        assert compiled == [((), {"device": True}, "twice")]

    def test_signatures_are_forwarded(self):
        calls = []

        def jit(*args, **kwargs):
            calls.append((args, kwargs))
            return lambda function: function

        rebinder = nb.rebinder_for(types.SimpleNamespace(jit=jit))
        rebinder.kernel(gpu.jit("void(float32[:])", fastmath=True)(lambda a: None))
        rebinder.kernel(gpu.jit(["void(int32[:])", "void(float32[:])"])(lambda a: None))
        assert calls[0] == (("void(float32[:])",), {"fastmath": True})
        assert calls[1] == ((["void(int32[:])", "void(float32[:])"],), {})

    def test_recursive_device_functions(self):
        def jit(*args, **kwargs):
            return lambda function: rebinder.rebind(function)

        rebinder = nb.rebinder_for(types.SimpleNamespace(jit=jit))
        with pytest.raises(UnigpuError, match="recursion"):
            rebinder.replacement(self_reference)


@pytest.mark.parametrize("kernel, expected", [
    (kernel_with_dynamic_shared, True), (kernel_with_imported_dynamic_shared, True),
    (kernel_calling_dynamic_shared, True), (kernel_with_static_shared, False),
    (kernel_with_an_imported_barrier, False)])
def test_dynamic_shared_memory_is_detected(kernel, expected):
    assert nb.uses_dynamic_shared(kernel) is expected


def test_dynamic_shared_memory_without_source_is_left_to_numba():
    namespace = {"gpu": gpu}
    exec("def kernel(out):\n    out[0] = gpu.shared.array(0, gpu.float32)[0]\n", namespace)
    assert nb.uses_dynamic_shared(namespace["kernel"]) is False


def test_dynamic_shared_memory_is_found_in_the_source_read():
    sources = function_of(SourceReader)
    sources.side_effect = ParsedSource
    assert nb.uses_dynamic_shared(kernel_calling_dynamic_shared, sources=sources) is True
    assert sources.call_count == 2


def test_missing_numba_types_are_added():
    numba = pytest.importorskip("numba")
    module = SimpleNamespace(float32="numba-float32")
    nb.add_missing_types(module)  # numba-cuda exports float32, but not float16
    assert module.float32 == "numba-float32"
    assert module.float16 is numba.types.float16


def test_missing_numba_types_without_numba(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)
    module = SimpleNamespace()
    nb.add_missing_types(module)
    assert not hasattr(module, "float16")


@requires_cuda
class TestWithTheCudaSimulator:
    def test_simulator_types_are_patched(self):
        module = cuda_module()
        if not nb.is_cuda_simulator(module):
            pytest.skip("real GPU: numba's simulator is not in use")
        from numba.cuda.simulator.kernelapi import FakeCUDAModule
        nb.patch_cuda_simulator(module)
        assert isinstance(FakeCUDAModule.float32, nb.SimulatorScalarType)
        assert FakeCUDAModule.float32(2) == np.float32(2)
        assert "float32" in repr(FakeCUDAModule.float32)

    def test_hip_backend_uses_the_same_code_path(self):
        provider = nb.hip_provider(cuda_module)
        (platform,) = provider.get_platforms()
        (device,) = platform.get_devices()
        assert platform.name == "AMD ROCm (HIP)" and device.info.vendor == "AMD"
        driver = device.create_driver()

        @gpu.jit
        def add_one(a):
            i = gpu.grid(1)
            if i < a.size:
                a[i] += 1

        array = driver.to_device(np.arange(8, dtype=np.float32))
        driver.launch(add_one, LaunchParameters.create((1, 8)), [array])
        np.testing.assert_array_equal(array.copy_to_host(), np.arange(8) + 1)
        assert "unavailable" in driver.inspect(add_one, [array]) or driver.inspect(add_one,
                                                                                    [array])

    def test_hip_refuses_what_numba_hip_does_not_support(self):
        device = nb.hip_provider(cuda_module).get_platforms()[0].get_devices()[0]
        driver = device.create_driver()

        @gpu.jit(device=True)
        def report(x):
            print(x)

        @gpu.jit
        def count(hist, values):
            gpu.atomic.add(hist, 0, 1)
            report(values[0])

        args = [driver.to_device(np.zeros(1, np.int32)),
                driver.to_device(np.zeros(1, np.float32))]
        message = r"count\(\): numba-hip does not support atomic .*, print\(\) .*\"opencl\""
        with pytest.raises(CompilationError, match=message):
            driver.launch(count, LaunchParameters.create((1, 1)), args)

    def test_hip_refuses_dynamic_shared_memory(self):
        device = nb.hip_provider(cuda_module).get_platforms()[0].get_devices()[0]
        driver = device.create_driver()
        kernel = gpu.jit(kernel_calling_dynamic_shared)
        args = [driver.to_device(np.zeros(1, np.float32))]
        message = (r"kernel_calling_dynamic_shared\(\): numba-hip does not support "
                   r"dynamic shared memory")
        with pytest.raises(CompilationError, match=message):
            driver.launch(kernel, LaunchParameters.create((1, 1), sharedmem=4), args)

    def test_cuda_supports_the_whole_language(self):
        device = nb.cuda_provider(cuda_module).get_platforms()[0].get_devices()[0]

        @gpu.jit
        def count(hist):
            gpu.atomic.add(hist, 0, 1)

        driver = device.create_driver()
        hist = driver.to_device(np.zeros(1, np.int32))
        driver.launch(count, LaunchParameters.create((1, 4)), [hist])
        assert hist.copy_to_host()[0] == 4

    @pytest.mark.parametrize("kernel", [kernel_with_imported_warps,
                                        kernel_with_the_warps_of_the_module])
    def test_the_position_in_the_warp_is_read_for_each_thread(self, kernel):
        driver = cuda_driver()
        out = driver.to_device(np.zeros(40, np.int32))
        driver.launch(gpu.jit(kernel), LaunchParameters.create((1, 40)), [out])
        np.testing.assert_array_equal(out.copy_to_host(), 3200 + np.arange(40) % 32)

    def test_the_simulator_of_numba_refuses_the_warp_barrier(self):
        if not nb.is_cuda_simulator(cuda_module()):
            pytest.skip("real GPU: numba's simulator is not in use")
        driver = cuda_driver()
        out = driver.to_device(np.zeros(4, np.int32))
        with pytest.raises(CompilationError, match="numba's CUDA simulator does not support"):
            driver.launch(gpu.jit(kernel_synchronizing_its_warp),
                          LaunchParameters.create((1, 4)), [out])

    def test_driver_streams_events_and_buffers(self):
        device = nb.cuda_provider(cuda_module).get_platforms()[0].get_devices()[0]
        driver = device.create_driver()
        stream = driver.create_stream()
        stream.synchronize()
        start = driver.create_event()
        start.record(stream)
        start.synchronize()
        start.wait(stream)
        assert start.query()
        end = driver.create_event()
        end.record(stream)
        assert isinstance(start.elapsed_time(end), float)
        array = driver.to_device(np.arange(4, dtype=np.int32))
        assert array.buffer.typed(array).shape == (4,)
        bigger = driver.device_array(0, np.int32)
        assert bigger.buffer.typed(bigger).shape == (0,)
        driver.synchronize()

    def test_events_without_query(self):
        event = nb.NumbaEvent(None, SimpleNamespace(), True)
        assert event.query() is False
        event.recorded = True
        assert event.query() is True

    def test_events_are_queried_in_the_context_of_their_gpu(self):
        active = []

        @contextlib.contextmanager
        def activated():
            active.append(True)
            yield

        raw = SimpleNamespace(query=lambda: active == [True])
        assert nb.NumbaEvent(SimpleNamespace(activated=activated), raw, True).query() is True

    def test_driver_without_gpus_attribute(self):
        module = cuda_module()
        device = nb.cuda_provider(cuda_module).get_platforms()[0].get_devices()[0]
        bare = SimpleNamespace(default_stream=module.default_stream)
        driver = nb.NumbaDriver(device, bare)
        with driver.activated():
            pass


def test_numpy_incompatibility_is_explained():
    message = imports._explain(AttributeError("module 'numpy' has no attribute 'row_stack'"))
    assert "numpy<2.5" in message
    assert imports._explain(RuntimeError("other")) == "other"


@pytest.mark.parametrize("realization, interface", [
    (NamespaceRewriter, TreeRewriter), (PackageLimitations, Limitations),
    (PackageDescription, NumbaPackage),
    (CallableScalarType, SimulatorScalarType), (KernelContextProxy, SimulatorPrimitive)])
def test_the_realizations_of_the_numba_backend(realization, interface):
    assert realizes(realization, interface)
