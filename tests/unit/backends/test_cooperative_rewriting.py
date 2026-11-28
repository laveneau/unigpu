"""Rewriting of the kernels with barriers as generators (unit: the sources of the
functions and the detection of the barriers are mocked)."""

import ast

import pytest

from unigpu import lang
from unigpu.backends.sim import cooperative
from unigpu.backends.sim.cooperative import (REQUEST_FUNCTION, BarrierRequest, BarrierRewriter,
                                             BarrierVote, CooperativeCompiler,
                                             CooperativeUnavailableError, barrier_request)
from unigpu.compiler.source import FunctionSource, SourceReader
from unigpu.errors import TranslationError

from ..mocks import function_of, mock_of

MISSING = object()
ENVIRONMENT = {"syncthreads": lang.syncthreads, "syncthreads_count": lang.syncthreads_count,
               "gpu": lang, "range": range}


def source(text, environment=ENVIRONMENT, assigned=frozenset()):
    """Source of the function ``text``, its first line being line 10 of its file."""
    tree = ast.parse(text).body[0]
    double = mock_of(FunctionSource, tree=tree, environment=dict(environment), firstline=10,
                     assigned_names=frozenset(assigned))
    double.lookup.side_effect = lambda name: double.environment.get(name, MISSING)
    double.rebuild.side_effect = rebuild
    return double


def rebuild(tree, namespace):
    """Function of ``tree``, defined in ``namespace``."""
    module = ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))
    exec(compile(module, "<kernel>", "exec"), namespace)
    return namespace[tree.name]


def rewritten(text, generators=None, **options):
    """Source of the function ``text`` once rewritten."""
    names = (generators or {}).get
    tree = BarrierRewriter(source(text, **options), lambda target: names(id(target))).visit(
        ast.parse(text).body[0])
    return ast.unparse(tree)


@pytest.mark.parametrize("kind, contribution, count, threads, reply", [
    ("syncthreads", 0, 0, 4, None), ("syncthreads_count", 1, 3, 4, 3),
    ("syncthreads_and", 1, 4, 4, 1), ("syncthreads_and", 1, 3, 4, 0),
    ("syncthreads_or", 0, 1, 4, 1), ("syncthreads_or", 0, 0, 4, 0),
])
def test_the_reply_of_a_barrier_depends_on_its_kind(kind, contribution, count, threads, reply):
    vote = BarrierVote(kind, contribution, 12)
    assert isinstance(vote, BarrierRequest) and vote.reply(count, threads) == reply


@pytest.mark.parametrize("kind, predicate, contribution", [
    ("syncthreads", None, 0), ("syncthreads_count", 5, 1), ("syncthreads_or", 0, 0),
])
def test_a_request_holds_the_vote_of_its_thread(kind, predicate, contribution):
    assert barrier_request(kind, predicate, 7) == BarrierVote(kind, contribution, 7)


def test_the_predicate_of_a_vote_is_an_integer():
    with pytest.raises(TypeError, match="must be an integer"):
        barrier_request("syncthreads_and", True, 7)


def test_a_barrier_becomes_a_yield_of_its_request():
    assert rewritten("def k(a):\n    syncthreads()\n    n = gpu.syncthreads_count(a[0])") == (
        f"def k(a):\n    yield {REQUEST_FUNCTION}('syncthreads', None, 11)\n"
        f"    n = (yield {REQUEST_FUNCTION}('syncthreads_count', a[0], 12))")


@pytest.mark.parametrize("text, assigned", [
    ("def k():\n    syncthreads = f\n    syncthreads()", {"syncthreads"}),
    ("def k(t):\n    t.syncthreads()", {"t"}),
    ("def k():\n    unknown.syncthreads()", ()),
    ("def k(f):\n    f()()", ()),
    ("def k():\n    range(3)", ()),
])
def test_other_calls_are_kept(text, assigned):
    assert rewritten(text, assigned=assigned) == text


def test_a_device_function_with_barriers_is_called_as_a_generator():
    def device():
        """Device function with barriers."""
    environment = {**ENVIRONMENT, "device": device}
    assert rewritten("def k(a):\n    device(a, n=1)", {id(device): "_g"},
                     environment=environment) == "def k(a):\n    yield from _g(a, n=1)"


class Device:
    """Device function: its Python function is ``py_func``."""

    __unigpu_device__ = True

    def __init__(self, py_func):
        self.py_func = py_func


def kernel(a):
    """Kernel standing for the function whose source is read."""


def device_function(a):
    """Device function standing for the function whose source is read."""


@pytest.fixture
def sources():
    return function_of(SourceReader)


def test_a_kernel_with_barriers_is_compiled_as_a_generator(sources):
    sources.return_value = source("def k(a):\n    a[0] = 1\n    syncthreads()\n    a[1] = 2")
    generator = CooperativeCompiler(sources).compile(kernel)
    values = [0, 0]
    steps = generator(values)
    assert next(steps) == BarrierVote("syncthreads", 0, 12) and values == [1, 0]
    with pytest.raises(StopIteration):
        steps.send(None)
    assert values == [1, 2]


def test_a_kernel_is_compiled_once(sources):
    sources.return_value = source("def k():\n    syncthreads()")
    compiler = CooperativeCompiler(sources)
    assert compiler.compile(kernel) is compiler.compile(kernel)
    sources.assert_called_once_with(kernel)


def test_a_device_function_with_barriers_is_compiled_too(sources, monkeypatch):
    monkeypatch.setattr(cooperative, "uses_barrier", lambda function: True)
    device = Device(device_function)
    sources.side_effect = lambda function: {
        kernel: source("def k(a):\n    d(a)", {**ENVIRONMENT, "d": device}),
        device_function: source("def d(a):\n    syncthreads()\n    a[0] = 3"),
    }[function]
    values = [0]
    assert list(CooperativeCompiler(sources).compile(kernel)(values)) == [
        BarrierVote("syncthreads", 0, 11)]
    assert values == [3]


def test_a_device_function_without_barrier_is_called_as_it_is(sources, monkeypatch):
    monkeypatch.setattr(cooperative, "uses_barrier", lambda function: False)
    device = Device(device_function)
    sources.return_value = source("def k(a):\n    d(a)\n    syncthreads()",
                                  {**ENVIRONMENT, "d": device})
    CooperativeCompiler(sources).compile(kernel)
    sources.assert_called_once_with(kernel)


@pytest.mark.parametrize("text, message", [
    ("def k(a):\n    a[0] = 1", "barrier not found in the source"),
    ("def k(a):\n    x = [syncthreads() for i in range(2)]", "yield"),
])
def test_a_kernel_that_cannot_be_rewritten_is_refused(sources, text, message):
    sources.return_value = source(text)
    with pytest.raises(CooperativeUnavailableError, match=message):
        CooperativeCompiler(sources).compile(kernel)


def test_a_kernel_without_source_is_refused(sources):
    sources.side_effect = TranslationError("source not found")
    with pytest.raises(CooperativeUnavailableError, match="source not found"):
        CooperativeCompiler(sources).compile(kernel)


def test_a_recursion_between_functions_with_barriers_is_refused(sources, monkeypatch):
    monkeypatch.setattr(cooperative, "uses_barrier", lambda function: True)
    sources.return_value = source("def k(a):\n    k(a)\n    syncthreads()",
                                  {**ENVIRONMENT, "k": Device(kernel)})
    with pytest.raises(CooperativeUnavailableError, match="recursion between functions"):
        CooperativeCompiler(sources).compile(kernel)
