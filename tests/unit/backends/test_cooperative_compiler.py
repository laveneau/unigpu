"""Compilation of the kernels that stop as generators (unit: the sources of the functions,
the rewriting of their barriers and of their loops, and the detection of the barriers are
mocked)."""

import ast
import tokenize

import pytest

from unigpu.backends.sim import cooperative
from unigpu.backends.sim.cooperative import (REQUEST_FUNCTION, BarrierCompiler,
                                             CooperativeCompiler, CooperativeUnavailableError,
                                             LoopRewriting)
from unigpu.compiler.source import FunctionSource, SourceReader, TreeRewriter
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
def loops():
    """Makes the rewriter of the loops, which keeps the tree it is given."""
    factory = function_of(LoopRewriting)
    factory.return_value = mock_of(TreeRewriter)
    factory.return_value.visit.side_effect = lambda tree: tree
    return factory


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


def test_a_kernel_is_rebuilt_from_a_rewritten_copy_of_its_tree(loops, sources, rewriter):
    read = sources.return_value
    assert CooperativeCompiler(loops, sources).compile(kernel) is generator_version
    assert rewriter.call_args.args[0] is read
    (tree,) = rewriter.return_value.visit.call_args.args
    assert tree is not read.tree and ast.dump(tree) == ast.dump(read.tree)
    loops.assert_called_once_with(read)
    loops.return_value.visit.assert_called_once_with(rewriter.return_value.visit.return_value)
    rewritten, namespace = read.rebuild.call_args.args
    assert rewritten is rewriter.return_value.visit.return_value
    assert namespace == {"gpu": "lang", REQUEST_FUNCTION: cooperative.barrier_request}


def test_a_kernel_is_compiled_once(loops, sources, rewriter):
    compiler = CooperativeCompiler(loops, sources)
    assert compiler.compile(kernel) is compiler.compile(kernel)
    sources.assert_called_once_with(kernel)


def test_a_refused_kernel_is_read_once(loops, sources, rewriter):
    sources.side_effect = TranslationError("source not found")
    compiler = CooperativeCompiler(loops, sources)
    for _ in range(2):
        with pytest.raises(CooperativeUnavailableError, match="source not found"):
            compiler.compile(kernel)
    sources.assert_called_once_with(kernel)


def test_a_kernel_whose_loops_are_refused_is_refused(loops, sources, rewriter):
    loops.return_value.visit.side_effect = CooperativeUnavailableError("cannot be followed")
    with pytest.raises(CooperativeUnavailableError, match="cannot be followed"):
        CooperativeCompiler(loops, sources).compile(kernel)


def test_a_kernel_that_never_stops_is_refused(loops, sources, rewriter):
    sources.return_value = source(plain_version)
    with pytest.raises(CooperativeUnavailableError, match="barrier not found in the source"):
        CooperativeCompiler(loops, sources).compile(kernel)


def test_a_barrier_where_yield_is_forbidden_is_refused(loops, sources, rewriter):
    sources.return_value.rebuild.side_effect = SyntaxError("'yield' inside list comprehension")
    with pytest.raises(CooperativeUnavailableError, match="'yield' inside list comprehension"):
        CooperativeCompiler(loops, sources).compile(kernel)


@pytest.mark.parametrize("error", [
    TranslationError("source not found"), SyntaxError("source not found"),
    ValueError("source not found"), tokenize.TokenError("source not found")])
def test_a_kernel_whose_source_cannot_be_read_is_refused(loops, sources, rewriter, error):
    sources.side_effect = error
    with pytest.raises(CooperativeUnavailableError, match="source not found"):
        CooperativeCompiler(loops, sources).compile(kernel)


def test_a_device_function_that_stops_is_compiled_too(loops, sources, rewriter):
    device = Device(device_function)
    visits, names = [], []

    def visit(tree):
        """The kernel calls the device function; the device function calls nothing."""
        visits.append(tree)
        if len(visits) == 1:
            names.append(generator_name(rewriter)(device))
    rewriter.return_value.visit.side_effect = visit
    compiler = CooperativeCompiler(loops, sources)
    compiler.compile(kernel)
    name = f"_ug_generator_device_function_{id(device)}"
    assert names[0] == name
    assert sources.return_value.rebuild.call_args.args[1][name] is \
        compiler.compile(device_function)


def test_a_device_function_that_never_stops_is_called_as_it_is(loops, sources, rewriter,
                                                               uses_barrier):
    uses_barrier.return_value = False
    CooperativeCompiler(loops, sources).compile(kernel)
    sources.return_value = source(plain_version)
    assert generator_name(rewriter)(Device(device_function)) is None
    uses_barrier.assert_called_once_with(device_function)


def test_a_device_function_with_barriers_must_be_compiled(loops, sources, rewriter,
                                                          uses_barrier):
    CooperativeCompiler(loops, sources).compile(kernel)
    sources.side_effect = TranslationError("source not found")
    with pytest.raises(CooperativeUnavailableError, match="source not found"):
        generator_name(rewriter)(Device(device_function))


def test_another_function_is_called_as_it_is(loops, sources, rewriter):
    CooperativeCompiler(loops, sources).compile(kernel)
    assert generator_name(rewriter)(len) is None
    sources.assert_called_once_with(kernel)


def test_a_recursive_function_without_barrier_is_called_as_it_is(loops, sources, rewriter,
                                                                 uses_barrier):
    """Its generator version would take its name, and be called in its place."""
    uses_barrier.return_value, names = False, []

    def visit(tree):
        """The kernel calls the device function, which calls itself."""
        names.append(generator_name(rewriter)(Device(device_function)))
        return tree
    rewriter.return_value.visit.side_effect = visit
    assert CooperativeCompiler(loops, sources).compile(kernel) is generator_version
    assert names == [None]


def test_a_recursion_between_functions_with_barriers_is_refused(loops, sources, rewriter,
                                                                 uses_barrier):
    rewriter.return_value.visit.side_effect = lambda tree: generator_name(rewriter)(
        Device(kernel))
    with pytest.raises(CooperativeUnavailableError, match="recursion between functions"):
        CooperativeCompiler(loops, sources).compile(kernel)
