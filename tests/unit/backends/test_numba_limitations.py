"""Features that a numba package does not provide (unit: the reading of the code and
of the sources of the functions is mocked)."""

import ast

import pytest

from unigpu import lang
from unigpu.backends.numba_backend import limitations as module
from unigpu.backends.numba_backend.limitations import (CUDA_SIMULATOR_LIMITATIONS,
                                                       HIP_LIMITATIONS, NO_LIMITATIONS,
                                                       Limitations, PackageLimitations,
                                                       uses_dynamic_shared)
from unigpu.compiler.source import FunctionSource, SourceReader
from unigpu.core.driver import KernelSpec
from unigpu.errors import CompilationError, TranslationError

from ..mocks import function_of, mock_of, realizes

MISSING = object()
LIMITED = PackageLimitations(library="numba-x", features={"atomic": "atomics", "print": "print"},
                             advice="Use OpenCL.", dynamic_shared="dynamic shared memory")


def kernel(a):
    """Kernel whose code is read by the mocks."""


@pytest.fixture
def used(monkeypatch):
    """Names used by the kernel, and whether it declares dynamic shared memory."""
    state = {"names": set(), "dynamic": False}
    monkeypatch.setattr(module, "names_with_callees", lambda function: state["names"])
    monkeypatch.setattr(module, "uses_dynamic_shared", lambda function: state["dynamic"])
    return state


def test_the_limitations_of_a_package_realize_their_interface():
    assert realizes(PackageLimitations, Limitations)
    assert HIP_LIMITATIONS.library == "numba-hip" and NO_LIMITATIONS.features == {}


def test_the_simulator_of_numba_has_no_warp_barrier(used):
    used["names"] = {"warpsize", "laneid"}
    CUDA_SIMULATOR_LIMITATIONS.check(mock_of(KernelSpec, py_func=kernel))
    used["names"] = {"syncwarp"}
    with pytest.raises(CompilationError) as raised:
        CUDA_SIMULATOR_LIMITATIONS.check(mock_of(KernelSpec, py_func=kernel))
    assert "numba's CUDA simulator does not support syncwarp()" in str(raised.value)
    assert 'gpu.select_device("sim")' in str(raised.value)


def test_a_kernel_without_the_missing_features_is_accepted(used):
    used["names"] = {"syncthreads"}
    LIMITED.check(mock_of(KernelSpec, py_func=kernel))


def test_a_kernel_using_missing_features_is_refused_with_advice(used):
    used["names"], used["dynamic"] = {"atomic", "print"}, True
    with pytest.raises(CompilationError, match=r"kernel\(\): numba-x does not support atomics, "
                                               r"print, dynamic shared memory\. Use OpenCL\."):
        LIMITED.check(mock_of(KernelSpec, py_func=kernel))


def test_dynamic_shared_memory_is_only_checked_where_it_is_missing(used):
    used["dynamic"] = True
    PackageLimitations(library="numba-y").check(mock_of(KernelSpec, py_func=kernel))


def source(text, environment=None):
    """Source of the function ``text``, its globals being ``environment``."""
    double = mock_of(FunctionSource, tree=ast.parse(text).body[0])
    double.lookup.side_effect = lambda name: (environment or {}).get(name, MISSING)
    double.is_missing.side_effect = lambda value: value is MISSING
    return double


@pytest.fixture
def code(monkeypatch):
    """Global names of each function, and the objects they designate."""
    names, objects = {}, {}
    monkeypatch.setattr(module, "code_names", lambda function: names.get(function, set()))
    monkeypatch.setattr(module, "referenced", lambda function, name: objects.get(name))
    return names, objects


def reader(*sources):
    """Reader of the sources: the source of each function, in order of reading."""
    read = function_of(SourceReader)
    read.side_effect = list(sources)
    return read


@pytest.mark.parametrize("text, expected", [
    ("def k(a):\n    s = shared.array(0, float32)", True),
    ("def k(a):\n    s = gpu.shared.array(shape=0, dtype=float32)", True),
    ("def k(a):\n    s = shared.array(16, float32)", False),
    ("def k(a):\n    s = shared.array(shape=n, dtype=float32)", False),
    ("def k(a):\n    s = shared.array(dtype=float32)", False),
    ("def k(a):\n    s = local.array(0, float32)", False),
    ("def k(a):\n    s = other.array(0, float32)", False),
    ("def k(a):\n    s = gpu.nothing.array(0, float32)", False),
    ("def k(a):\n    s = make().array(0, float32)", False),
    ("def k(a):\n    s = array(0, float32)", False),
])
def test_dynamic_shared_memory_is_an_array_of_size_zero(code, text, expected):
    environment = {"shared": lang.shared, "gpu": lang, "local": lang.local}
    assert uses_dynamic_shared(kernel, sources=reader(source(text, environment))) is expected


def test_a_function_without_source_does_not_declare_it(code):
    read = function_of(SourceReader)
    read.side_effect = TranslationError("source not found")
    assert uses_dynamic_shared(kernel, sources=read) is False


class Device:
    """Device function: its Python function is ``py_func``."""

    __unigpu_device__ = True

    def __init__(self, py_func):
        self.py_func = py_func


def device_function(a):
    """Device function whose code is read by the mocks."""


def test_a_device_function_called_may_declare_it(code):
    names, objects = code
    names[kernel], objects["d"], objects["n"] = {"d", "n"}, Device(device_function), len
    read = reader(source("def k(a):\n    d(a)"),
                  source("def d(a):\n    s = shared.array(0, f)", {"shared": lang.shared}))
    assert uses_dynamic_shared(kernel, sources=read) is True


def test_a_recursion_is_examined_once(code):
    names, objects = code
    names[kernel], objects["k"] = {"k"}, Device(kernel)
    read = reader(source("def k(a):\n    k(a)"))
    assert uses_dynamic_shared(kernel, sources=read) is False
    assert read.call_count == 1
