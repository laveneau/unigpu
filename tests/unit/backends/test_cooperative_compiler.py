"""Compilation of the kernels with barriers as generators (unit: the sources of the functions,
their rewriting and the detection of the barriers are mocked)."""

import ast

import pytest

from unigpu.backends.sim import cooperative
from unigpu.backends.sim.cooperative import (REQUEST_FUNCTION, BarrierCompiler,
                                             CooperativeCompiler, CooperativeUnavailableError)
from unigpu.compiler.source import FunctionSource, SourceReader
from unigpu.errors import TranslationError

from ..mocks import function_of, mock_of, patched


def generator_version(a):
    """What the rebuilding of a rewritten kernel gives: a generator."""
    yield a


def plain_version(a):
    """What the rebuilding of a kernel without barrier gives."""


def kernel(a):
    """Kernel standing for the function whose source is read."""


def device_function(a):
    """Device function standing for the function whose source is read."""


class Device:
    """Device function: its Python function is ``py_func``."""

    __unigpu_device__ = True

    def __init__(self, py_func):
        self.py_func = py_func


def source(rebuilt=generator_version, environment=None):
    """Source of a function, rebuilt as ``rebuilt``."""
    double = mock_of(FunctionSource, tree=ast.parse("def k(a):\n    pass").body[0],
                     environment=dict(environment or {"gpu": "lang"}))
    double.rebuild.return_value = rebuilt
    return double


@pytest.fixture
def sources():
    reader = function_of(SourceReader)
    reader.return_value = source()
    return reader


@pytest.fixture
def rewriter(monkeypatch):
    return patched(monkeypatch, cooperative, "BarrierRewriter")


@pytest.fixture
def uses_barrier(monkeypatch):
    return patched(monkeypatch, cooperative, "uses_barrier", return_value=True)


def generator_name(rewriter):
    """Names of the generator versions that the compiler gave to the rewriter."""
    return rewriter.call_args.args[1]


def test_the_cooperative_compiler_is_a_barrier_compiler():
    assert issubclass(CooperativeCompiler, BarrierCompiler)


def test_a_kernel_is_rebuilt_from_a_rewritten_copy_of_its_tree(sources, rewriter):
    read = sources.return_value
    assert CooperativeCompiler(sources).compile(kernel) is generator_version
    assert rewriter.call_args.args[0] is read
    (tree,) = rewriter.return_value.visit.call_args.args
    assert tree is not read.tree and ast.dump(tree) == ast.dump(read.tree)
    rewritten, namespace = read.rebuild.call_args.args
    assert rewritten is rewriter.return_value.visit.return_value
    assert namespace == {"gpu": "lang", REQUEST_FUNCTION: cooperative.barrier_request}


def test_a_kernel_is_compiled_once(sources, rewriter):
    compiler = CooperativeCompiler(sources)
    assert compiler.compile(kernel) is compiler.compile(kernel)
    sources.assert_called_once_with(kernel)


def test_a_kernel_without_barrier_is_refused(sources, rewriter):
    sources.return_value = source(plain_version)
    with pytest.raises(CooperativeUnavailableError, match="barrier not found in the source"):
        CooperativeCompiler(sources).compile(kernel)


def test_a_barrier_where_yield_is_forbidden_is_refused(sources, rewriter):
    sources.return_value.rebuild.side_effect = SyntaxError("'yield' inside list comprehension")
    with pytest.raises(CooperativeUnavailableError, match="'yield' inside list comprehension"):
        CooperativeCompiler(sources).compile(kernel)


def test_a_kernel_without_source_is_refused(sources, rewriter):
    sources.side_effect = TranslationError("source not found")
    with pytest.raises(CooperativeUnavailableError, match="source not found"):
        CooperativeCompiler(sources).compile(kernel)


def test_a_device_function_with_barriers_is_compiled_too(sources, rewriter, uses_barrier):
    device = Device(device_function)
    visits, names = [], []

    def visit(tree):
        """The kernel calls the device function; the device function calls nothing."""
        visits.append(tree)
        if len(visits) == 1:
            names.append(generator_name(rewriter)(device))
    rewriter.return_value.visit.side_effect = visit
    compiler = CooperativeCompiler(sources)
    compiler.compile(kernel)
    name = f"_ug_generator_device_function_{id(device)}"
    assert names[0] == name
    assert sources.return_value.rebuild.call_args.args[1][name] is \
        compiler.compile(device_function)
    uses_barrier.assert_called_with(device_function)


def test_a_device_function_without_barrier_is_called_as_it_is(sources, rewriter, uses_barrier):
    uses_barrier.return_value = False
    CooperativeCompiler(sources).compile(kernel)
    assert generator_name(rewriter)(Device(device_function)) is None
    assert generator_name(rewriter)(len) is None
    sources.assert_called_once_with(kernel)
    uses_barrier.assert_called_once_with(device_function)


def test_a_recursion_between_functions_with_barriers_is_refused(sources, rewriter,
                                                                 uses_barrier):
    rewriter.return_value.visit.side_effect = lambda tree: generator_name(rewriter)(
        Device(kernel))
    with pytest.raises(CooperativeUnavailableError, match="recursion between functions"):
        CooperativeCompiler(sources).compile(kernel)
