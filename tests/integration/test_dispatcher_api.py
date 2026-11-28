"""jit decorator, configured kernels and public host-side functions."""

import builtins
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends import numba_backend as nb
from unigpu.backends.numba_backend import discovery
from unigpu.backends.sim.analysis import uses_barrier
from unigpu.compiler import types as T
from unigpu.core.provider import BackendUnavailableError
from unigpu.core.registry import ProviderRegistry
from unigpu.core.session import CachingSession, set_session
from unigpu.dispatcher import (CompiledFunction, ConfiguredKernel, DecoratedFunction,
                               DeviceSizedLaunch, ForAll, JitDeviceFunction, JitKernel,
                               SessionLaunch)

from fakes.platforms import FakeProvider

from unit.mocks import realizes


def body(a):
    a[0] = 1


@pytest.mark.parametrize("realization, interface", [
    (DecoratedFunction, CompiledFunction), (JitKernel, gpu.Kernel),
    (JitDeviceFunction, gpu.DeviceFunction), (SessionLaunch, ConfiguredKernel),
    (DeviceSizedLaunch, ForAll)])
def test_the_realizations_of_the_dispatcher(realization, interface):
    assert realizes(realization, interface)


def test_jit_forms():
    kernel = gpu.jit(body)
    assert isinstance(kernel, gpu.Kernel) and kernel.__name__ == "body"
    assert repr(kernel) == "<unigpu kernel body>"
    typed = gpu.jit("void(float32[:])")(body)
    assert typed.raw_signatures == ("void(float32[:])",) and len(typed.signatures) == 1
    device = gpu.jit(device=True)(body)
    assert isinstance(device, gpu.DeviceFunction) and repr(device) == \
        "<unigpu device function body>"
    with pytest.raises(TypeError, match="unknown"):
        gpu.jit(turbo=True)
    with pytest.raises(gpu.UnigpuError, match="malformed"):
        gpu.jit("float32")


def test_configuration_forms():
    kernel = gpu.jit(body)
    configured = kernel[4, 32]
    assert isinstance(configured, ConfiguredKernel) and configured.config.blockdim == (32, 1, 1)
    assert kernel[(2, 2), (8, 8), 0, 64].config.sharedmem == 64
    assert kernel.configure(1, 1).config.griddim == (1, 1, 1)
    assert isinstance(kernel.forall(100), ForAll)
    for bad in (4, (1,), (1, 2, 3, 4, 5)):
        with pytest.raises(gpu.LaunchError):
            kernel[bad]


def test_argument_types_follow_signatures():
    kernel = gpu.jit(["void(int32[:], int32)", "void(float32[:], float32)"])(lambda a, x: 0)
    types = kernel.argument_types([np.zeros(2, np.float32), 1.0], T.FLOAT64)
    assert types == (T.ContiguousArrayType(T.FLOAT32, 1), T.FLOAT32)
    with pytest.raises(TypeError, match="no declared signature"):
        kernel.argument_types([np.zeros(2, np.int64), 1], T.FLOAT64)
    free = gpu.jit(lambda a: 0)
    assert free.argument_types([np.zeros(2, np.int8)], T.FLOAT64) == (
        T.ContiguousArrayType(T.INT8, 1),)


def test_inspect_code_on_a_chosen_device(sim_device):
    kernel = gpu.jit(body)
    assert "def body" in kernel.inspect_code(np.zeros(1))
    assert "def body" in kernel.inspect_code(np.zeros(1), device="sim")


def test_detect_without_any_device(isolated_session, capsys):
    set_session(CachingSession(ProviderRegistry([FakeProvider("sim", [])]), environ={}))
    assert gpu.detect() is False
    assert not gpu.is_available()


@gpu.jit(device=True)
def ping(x):
    return ping(x)


def test_device_function_cycles_do_not_loop():
    assert not uses_barrier(ping.py_func)


@pytest.fixture
def numba_package(monkeypatch):
    """The ``numba`` package if it is installed, otherwise an empty package standing in for it."""
    try:
        import numba
    except ImportError:
        numba = ModuleType("numba")
        numba.__path__ = []  # a package: "from numba import cuda" looks for numba.cuda
        monkeypatch.setitem(sys.modules, "numba", numba)
    return numba


def test_backend_imports_succeed_when_the_package_exists(monkeypatch, numba_package):
    from unigpu.backends import metal, opencl
    from fakes.metal import FakeMetalModule, FakeMTLDevice
    fake_metal = FakeMetalModule([FakeMTLDevice()])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Metal", fake_metal)
    bridge = metal.load_bridge()
    assert isinstance(bridge, metal.PyObjCBridge) and bridge.metal is fake_metal
    fake_hip = SimpleNamespace(__name__="numba.hip")
    monkeypatch.setitem(sys.modules, "numba.hip", fake_hip)
    monkeypatch.setattr(numba_package, "hip", fake_hip, raising=False)
    assert nb.import_numba_hip() is fake_hip
    monkeypatch.setitem(sys.modules, "pyopencl", None)
    with pytest.raises(BackendUnavailableError, match="PyOpenCL"):
        opencl.import_pyopencl()


@pytest.mark.parametrize("name, loader", [("cuda", nb.import_numba_cuda),
                                          ("hip", nb.import_numba_hip)])
def test_numba_import_errors(monkeypatch, name, loader):
    real_import = builtins.__import__

    def failing_import(module, *args, **kwargs):
        fromlist = args[2] if len(args) > 2 else kwargs.get("fromlist")
        if module == "numba" and fromlist and name in fromlist:
            raise RuntimeError("library not found")
        return real_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(BackendUnavailableError, match="unusable"):
        loader()


def test_numba_cuda_not_installed(monkeypatch, numba_package):
    monkeypatch.setitem(sys.modules, "numba.cuda", None)
    monkeypatch.delattr(numba_package, "cuda", raising=False)
    with pytest.raises(BackendUnavailableError, match="not installed"):
        nb.import_numba_cuda()


def test_total_memory_through_the_context():
    class Gpus(dict):
        pass

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    module = SimpleNamespace(gpus={3: Context()},
                             current_context=lambda: SimpleNamespace(
                                 get_memory_info=lambda: (1, 4096)))
    assert discovery._total_memory(module, SimpleNamespace(id=3)) == 4096


def test_numba_inspect_returns_the_assembly(monkeypatch, numba_package):
    monkeypatch.setattr(numba_package, "typeof", lambda value: type(value).__name__,
                        raising=False)

    class Dispatcher:
        def compile(self, signature):
            self.signature = signature

        def inspect_asm(self, signature):
            return {signature: ".ptx of the kernel"}

    module = SimpleNamespace(default_stream=lambda: SimpleNamespace(),
                             jit=lambda *a, **k: (lambda function: Dispatcher()))
    device = SimpleNamespace(index=0, info=None)
    driver = nb.NumbaDriver(device, module)
    assert driver.inspect(gpu.jit(body), [1]) == ".ptx of the kernel"
