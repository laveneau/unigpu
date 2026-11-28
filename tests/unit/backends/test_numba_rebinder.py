"""Rebinding of a unigpu function to a numba module (unit: the equivalents, the sources, the
cache of the device functions, the inspection of the code, the rewriting of the namespaces and,
for the composition, the simulator and the rebinder are mocked)."""

import ast
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

import unigpu as gpu
from unigpu.backends.numba_backend import rebinding as rebinding_module
from unigpu.backends.numba_backend.equivalents import NumbaEquivalents
from unigpu.backends.numba_backend.rebinding import (NUMBA_MODULE_NAME, KernelRebinder,
                                                     NamespaceRewriter, NumbaRebinder,
                                                     rebinder_for)
from unigpu.compiler.source import FunctionSource, SourceReader
from unigpu.core.cache import CompilationCache
from unigpu.core.options import JitOptions
from unigpu.dispatcher import DeviceFunction, Kernel
from unigpu.errors import UnigpuError

from ..mocks import function_of, mock_of, patched, realizes


def fast_math():
    """Options of a function compiled with ``fastmath``."""
    options = mock_of(JitOptions)
    options.changed.return_value = {"fastmath": True}
    return options


def helper(x):
    return x


def device_function(py_func=helper):
    return mock_of(DeviceFunction, py_func=py_func, options=fast_math(), raw_signatures=())


def recording_module():
    """numba module whose ``jit`` returns the function it decorates, recording the call."""
    module = SimpleNamespace(calls=[])

    def jit(*args, **kwargs):
        module.calls.append((args, kwargs))
        return lambda function: ("compiled", function)

    module.jit = jit
    return module


@pytest.fixture(autouse=True)
def code_names(monkeypatch):
    """The names that the functions use: those of the kernels of these tests."""
    return patched(monkeypatch, rebinding_module, "code_names",
                   return_value={"gpu", "grid", "x"})


@pytest.fixture(autouse=True)
def cache(monkeypatch):
    """The cache of the device functions compiles each function once."""
    compiled = {}
    cache = mock_of(CompilationCache)
    cache.get_or_compile.side_effect = lambda owner, key, compile_: \
        compiled[owner] if owner in compiled else compiled.setdefault(owner, compile_())
    patched(monkeypatch, rebinding_module, "WeakCompilationCache", return_value=cache)
    return cache


class Rebinding:
    """Rebinder whose equivalents return the objects themselves, by default."""

    def __init__(self, module=None, namespaces=None):
        self.module = module or recording_module()
        self.equivalents = mock_of(NumbaEquivalents)
        self.equivalents.of.side_effect = lambda value: value
        self.equivalents.namespaces_on_their_own.return_value = namespaces or {}
        self.sources = function_of(SourceReader)
        self.rebinder = NumbaRebinder(self.module, self.equivalents, self.sources)


def reads_a_global(a):
    return gpu.grid(1) + a


def test_the_numba_rebinder_realizes_the_kernel_rebinder():
    assert realizes(NumbaRebinder, KernelRebinder)


class TestRebinderFor:
    @pytest.fixture
    def parts(self, monkeypatch):
        names = ("is_cuda_simulator", "simulator_objects", "ObjectEquivalents",
                 "ModuleEquivalents", "add_missing_types", "NumbaRebinder")
        return SimpleNamespace(**{name: patched(monkeypatch, rebinding_module, name)
                                  for name in names})

    def test_the_simulator_gets_its_own_objects(self, parts):
        parts.is_cuda_simulator.return_value = True
        module = SimpleNamespace(jit=None)
        assert rebinder_for(module) is parts.NumbaRebinder.return_value
        parts.ObjectEquivalents.assert_called_once_with(parts.simulator_objects.return_value)
        parts.NumbaRebinder.assert_called_once_with(module, parts.ObjectEquivalents.return_value)
        parts.add_missing_types.assert_not_called()

    def test_a_compiling_module_gets_the_missing_types_and_its_attributes(self, parts):
        parts.is_cuda_simulator.return_value = False
        module = SimpleNamespace(jit=None)
        assert rebinder_for(module) is parts.NumbaRebinder.return_value
        parts.add_missing_types.assert_called_once_with(module)
        parts.ModuleEquivalents.assert_called_once_with(module)
        parts.NumbaRebinder.assert_called_once_with(module, parts.ModuleEquivalents.return_value)


class TestReplacement:
    def test_the_modules_of_unigpu_become_the_numba_module(self):
        rebinding = Rebinding()
        assert rebinding.rebinder.replacement(gpu) is rebinding.module
        assert rebinding.rebinder.replacement(gpu.lang) is rebinding.module

    def test_the_other_objects_are_given_by_the_equivalents(self):
        rebinding = Rebinding()
        rebinding.equivalents.of.side_effect = None
        rebinding.equivalents.of.return_value = "numba-grid"
        assert rebinding.rebinder.replacement(gpu.grid) == "numba-grid"
        rebinding.equivalents.of.assert_called_once_with(gpu.grid)

    def test_a_device_function_is_compiled_once(self, cache):
        rebinding = Rebinding()
        function = device_function()
        first = rebinding.rebinder.replacement(function)
        assert rebinding.rebinder.replacement(function) is first
        cache.get_or_compile.assert_called_with(function, "device", ANY)
        assert rebinding.module.calls == [((), {"device": True, "fastmath": True})]
        assert first[0] == "compiled" and first[1].__name__ == "helper"

    def test_a_recursion_between_device_functions_is_refused(self):
        rebinding = Rebinding()
        function = device_function(reads_a_global)
        rebinding.module.jit = lambda *args, **kwargs: (
            lambda rebound: rebinding.rebinder.device_function(function))
        with pytest.raises(UnigpuError, match=r"recursion .*\(reads_a_global\)"):
            rebinding.rebinder.device_function(function)


class TestKernel:
    @pytest.mark.parametrize("signatures, arguments", [
        ((), ()), (("void(int32[:])",), ("void(int32[:])",)),
        (("void(int32[:])", "void(float32[:])"), (["void(int32[:])", "void(float32[:])"],))])
    def test_the_signatures_and_the_options_are_given_to_numba(self, signatures, arguments):
        rebinding = Rebinding()
        kernel = mock_of(Kernel, py_func=reads_a_global, options=fast_math(),
                         raw_signatures=signatures)
        result = rebinding.rebinder.kernel(kernel)
        assert rebinding.module.calls == [(arguments, {"fastmath": True})]
        assert result[0] == "compiled" and result[1].__name__ == "reads_a_global"


class TestRebind:
    def test_the_globals_and_the_closure_are_replaced(self):
        rebinding = Rebinding()
        position = gpu.threadIdx

        def kernel(a):
            a[0] = position.x + gpu.grid(1)

        rebound = rebinding.rebinder.rebind(kernel)
        assert rebound.__globals__["gpu"] is rebinding.module
        assert rebound.__closure__[0].cell_contents is position
        rebinding.equivalents.of.assert_any_call(position)
        assert rebound.__qualname__ == kernel.__qualname__ and rebound.__doc__ is None
        rebinding.sources.assert_not_called()

    def test_the_namespaces_on_their_own_are_rewritten_in_the_source(self, monkeypatch):
        rewriter = patched(monkeypatch, rebinding_module, "NamespaceRewriter")
        rebinding = Rebinding(namespaces={"sh": "shared"})
        tree = ast.parse("def kernel(out):\n    out[0] = sh.array(1, int)[0]\n").body[0]
        source = mock_of(FunctionSource, tree=tree, environment={"gpu": gpu, "other": 1})
        source.rebuild.return_value = rebuilt = Mock()
        rebinding.sources.return_value = source
        assert rebinding.rebinder.rebind(reads_a_global) is rebuilt
        rewriter.assert_called_once_with({"sh": "shared"})
        (copied,) = rewriter.return_value.visit.call_args.args
        assert copied is not tree and ast.dump(copied) == ast.dump(tree)
        rewritten, namespace = source.rebuild.call_args.args
        assert rewritten is rewriter.return_value.visit.return_value
        assert namespace == {"gpu": rebinding.module, "other": 1,
                             NUMBA_MODULE_NAME: rebinding.module}
        assert rebuilt.__qualname__ == reads_a_global.__qualname__
        assert rebuilt.__module__ == reads_a_global.__module__

    def test_a_source_that_cannot_be_read_is_explained(self):
        rebinding = Rebinding(namespaces={"tid": "threadIdx", "sh": "shared"})
        rebinding.sources.side_effect = UnigpuError("no source")
        with pytest.raises(UnigpuError, match=r"no source\. numba needs it to rewrite shared, "
                                              r"threadIdx.*write gpu\.shared"):
            rebinding.rebinder.rebind(reads_a_global)


class TestNamespaceRewriter:
    def test_the_names_read_become_attributes_of_the_numba_module(self):
        tree = ast.parse("sh = tid\nother = tid.x + sh.array(1)")
        rewritten = NamespaceRewriter({"tid": "threadIdx", "sh": "shared"}).visit(tree)
        assert ast.unparse(rewritten) == (
            f"sh = {NUMBA_MODULE_NAME}.threadIdx\n"
            f"other = {NUMBA_MODULE_NAME}.threadIdx.x + {NUMBA_MODULE_NAME}.shared.array(1)")
