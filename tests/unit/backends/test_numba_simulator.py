"""What numba's CUDA simulator lacks, added (unit: numba's modules are mocked)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from unigpu import lang
from unigpu.backends.numba_backend import simulator
from unigpu.backends.numba_backend.simulator import (CallableScalarType, KernelContextProxy,
                                                     SimulatorPrimitive, SimulatorScalarType)

from ..mocks import patched, realizes


@pytest.fixture
def modules(monkeypatch):
    """Install modules in ``sys.modules``, by their name."""
    def install(**named):
        for name, module in named.items():
            monkeypatch.setitem(sys.modules, name.replace("__", "."), module)
    return install


def test_the_simulator_is_recognized_by_its_fake_kernels():
    assert simulator.is_cuda_simulator(SimpleNamespace(FakeCUDAKernel=object))
    assert not simulator.is_cuda_simulator(SimpleNamespace())


def test_a_scalar_type_of_the_simulator_converts_and_is_called():
    float32 = CallableScalarType(np.float32)
    assert realizes(CallableScalarType, SimulatorScalarType)
    assert (float32.dtype, float32.itemsize) == (np.dtype(np.float32), 4)
    assert float32(1.5) == np.float32(1.5) and type(float32(1)) is np.float32
    assert repr(float32) == "<simulation type float32>"


def test_a_primitive_is_fetched_in_the_context_of_the_running_kernel(modules):
    context = SimpleNamespace(threadIdx=SimpleNamespace(x=3), grid=lambda n, k=0: (n, k))
    modules(numba__cuda__simulator__kernel=SimpleNamespace(_get_kernel_context=lambda: context))
    assert realizes(KernelContextProxy, SimulatorPrimitive)
    assert KernelContextProxy("threadIdx").x == 3
    assert KernelContextProxy("grid")(1, k=2) == (1, 2)


def test_the_objects_of_the_simulator_replace_the_primitives_and_the_types():
    objects = simulator.simulator_objects()
    assert isinstance(objects[id(lang.grid)], KernelContextProxy)
    assert objects[id(lang.float32)].dtype == np.dtype(np.float32)
    assert set(objects) == {id(getattr(lang, name))
                            for name in (*lang.PRIMITIVE_NAMES, *lang.DTYPE_NAMES)}


@pytest.mark.parametrize("name", ["warpsize", "laneid"])
def test_the_integers_are_read_in_the_context_of_the_running_kernel(name, modules, monkeypatch):
    deferred = patched(monkeypatch, simulator, "DeferredInteger",
                       side_effect=lambda name, read: (name, read))
    context = SimpleNamespace(warpsize=32, laneid=5)
    modules(numba__cuda__simulator__kernel=SimpleNamespace(_get_kernel_context=lambda: context))
    shown, read = simulator.simulator_objects()[id(getattr(lang, name))]
    assert shown == name and read() == getattr(context, name)
    context.laneid = context.warpsize = 7
    assert read() == 7
    assert deferred.call_count == 2


def test_the_types_that_numba_does_not_export_are_added(modules):
    modules(numba=SimpleNamespace(types=SimpleNamespace(float16="f16", float32="f32")))
    module = SimpleNamespace(float32="own")
    simulator.add_missing_types(module)
    assert (module.float16, module.float32) == ("f16", "own")
    assert not hasattr(module, "int8")


def test_without_numba_no_type_is_added(modules):
    modules(numba=None)
    module = SimpleNamespace()
    simulator.add_missing_types(module)
    assert vars(module) == {}


def test_the_fake_module_of_the_simulator_receives_the_types(modules):
    own = CallableScalarType(np.int8)

    class FakeCUDAModule:
        int8 = own
        float32 = "not a type of the simulator"

    modules(numba__cuda__simulator=SimpleNamespace(
        kernelapi=SimpleNamespace(FakeCUDAModule=FakeCUDAModule)))
    simulator.patch_cuda_simulator(SimpleNamespace())
    assert FakeCUDAModule.int8 is own
    assert FakeCUDAModule.float32.dtype == np.dtype(np.float32)
    assert all(isinstance(getattr(FakeCUDAModule, n), SimulatorScalarType)
               for n in lang.DTYPE_NAMES)
