"""Rewriting of the barriers of a function as yields (unit: the source of the function and
the names of the generators are mocked)."""

import ast

import pytest

from unigpu import lang
from unigpu.backends.sim.cooperative import REQUEST_FUNCTION, BarrierRewriter
from unigpu.compiler.source import FunctionSource

from ..mocks import mock_of

MISSING = object()
ENVIRONMENT = {"syncthreads": lang.syncthreads, "syncthreads_count": lang.syncthreads_count,
               "gpu": lang, "range": range}


def source(text, environment=ENVIRONMENT, assigned=frozenset()):
    """Source of the function ``text``, its first line being line 10 of its file."""
    tree = ast.parse(text).body[0]
    double = mock_of(FunctionSource, tree=tree, environment=dict(environment), firstline=10,
                     assigned_names=frozenset(assigned))
    double.lookup.side_effect = lambda name: double.environment.get(name, MISSING)
    return double


def rewritten(text, generators=None, **options):
    """Source of the function ``text`` once rewritten."""
    names = (generators or {}).get
    tree = BarrierRewriter(source(text, **options), lambda target: names(id(target))).visit(
        ast.parse(text).body[0])
    return ast.unparse(tree)


def test_a_barrier_becomes_a_yield_of_its_request():
    assert rewritten("def k(a):\n    syncthreads()\n    n = gpu.syncthreads_count(a[0])") == (
        f"def k(a):\n    yield {REQUEST_FUNCTION}('syncthreads', None, 11)\n"
        f"    n = (yield {REQUEST_FUNCTION}('syncthreads_count', a[0], 12))")


def test_the_barrier_of_a_warp_becomes_a_yield_too():
    assert rewritten("def k():\n    gpu.syncwarp()") == \
        f"def k():\n    yield {REQUEST_FUNCTION}('syncwarp', None, 11)"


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
