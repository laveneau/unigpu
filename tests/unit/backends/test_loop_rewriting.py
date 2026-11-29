"""Rewriting of the loops, to follow their progress (unit: the source of the function is
mocked)."""

import ast
import textwrap

import pytest

from unigpu.backends.sim.cooperative import REQUEST_FUNCTION, CooperativeUnavailableError
from unigpu.backends.sim.loops import FIRST_STOP, KeptLoops, LoopRewriter
from unigpu.compiler.source import FunctionSource, TreeRewriter

from ..mocks import mock_of


#: Turns between two stops, in the tests.
PERIOD = 8


def kernel(a):
    """Function whose source is read."""


def source(name="k", py_func=kernel):
    """Source of the function ``name``, its first line being line 10 of its file."""
    return mock_of(FunctionSource, firstline=10, name=name, py_func=py_func)


def rewritten(text, **options):
    """Source of the function ``text`` once rewritten."""
    tree = ast.parse(textwrap.dedent(text).strip()).body[0]
    return ast.unparse(LoopRewriter(source(**options)).visit(tree))


def unchanged(text):
    return ast.unparse(ast.parse(textwrap.dedent(text)))


def test_the_rewriters_are_tree_rewriters():
    assert issubclass(LoopRewriter, TreeRewriter) and issubclass(KeptLoops, TreeRewriter)


def test_a_while_loop_stops_from_time_to_time():
    assert rewritten("""
        def k(a):
            while a[0] == 0:
                a[1] = 2
    """) == unchanged(f"""
        def k(a):
            _ug_pace_0 = {tuple(range(FIRST_STOP))}
            while True:
                for _ug_pace_turn in _ug_pace_0:
                    if not a[0] == 0:
                        break
                    a[1] = 2
                else:
                    _ug_pace_0 = (yield {REQUEST_FUNCTION}('while', None, 11))
                    continue
                break
    """)


def run(text, *args):
    """Number of stops, and result, of the function ``text`` once rewritten, with stops
    ``PERIOD`` turns apart after the first one."""
    namespace = {REQUEST_FUNCTION: lambda *request: request}
    exec(rewritten(text), namespace)
    generator, stops, turns = namespace["k"](*args), 0, None
    while True:
        try:
            generator.send(turns)
        except StopIteration as end:
            return stops, end.value
        stops, turns = stops + 1, tuple(range(PERIOD))


@pytest.mark.parametrize("turns, stops", [
    (0, 0), (1, 0), (FIRST_STOP - 1, 0), (FIRST_STOP, 1), (FIRST_STOP + PERIOD - 1, 1),
    (FIRST_STOP + PERIOD, 2), (FIRST_STOP + 3 * PERIOD + 1, 4),
])
def test_a_rewritten_loop_makes_the_same_turns(turns, stops):
    assert run("""
        def k(n):
            i = 0
            while i < n:
                i += 1
            return i
    """, turns) == (stops, turns)


def test_a_rewritten_loop_keeps_its_break_and_its_continue():
    assert run("""
        def k(n):
            i = odd = 0
            while True:
                i += 1
                if i == n:
                    break
                if i % 2 == 0:
                    continue
                odd += 1
            return i, odd
    """, FIRST_STOP + PERIOD + 2) == (2, (FIRST_STOP + PERIOD + 2, (FIRST_STOP + PERIOD) // 2 + 1))


def test_a_rewritten_loop_does_not_use_the_names_of_the_kernel():
    assert run("""
        def k(range):
            while range > 0:
                range -= 1
            return range
    """, 3) == (0, 0)


def test_a_while_loop_with_an_else_is_refused():
    with pytest.raises(CooperativeUnavailableError, match="progress of its loops"):
        rewritten("""
            def k(a):
                for i in a:
                    while i:
                        i -= 1
                    else:
                        break
        """)


def test_a_for_loop_that_may_stop_shows_its_range_and_its_turn():
    assert rewritten("""
        def k(n):
            for i in range(n):
                yield i
    """) == unchanged("""
        def k(n):
            _ug_items_0 = range(n)
            _ug_turn_0 = 0
            for i in _ug_items_0:
                _ug_turn_0 += 1
                yield i
    """)


def test_a_for_loop_that_never_stops_is_kept():
    text = """
        def k(n):
            for i in range(n):
                n = i
    """
    assert rewritten(text) == unchanged(text)


def test_each_loop_has_its_own_variables():
    text = rewritten("""
        def k(a):
            for i in range(3):
                while a[i]:
                    while a[0]:
                        pass
            while a[1]:
                pass
    """)
    assert [text.count(f"in _ug_pace_{n}:") for n in range(4)] == [1, 1, 0, 1]
    assert text.count("_ug_turn_2 = 0\n") == 1


def test_the_added_statements_have_the_line_of_their_loop():
    tree = ast.parse("def k(a):\n    a[0] = 1\n    while a[0]:\n        pass").body[0]
    first_turns, loop = LoopRewriter(source()).visit(tree).body[1:]
    assert [node.lineno for node in ast.walk(loop) if isinstance(node, ast.Pass)] == [4]
    assert {node.lineno for added in (first_turns, loop) for node in ast.walk(added)
            if hasattr(node, "lineno") and not isinstance(node, ast.Pass)} == {3}


@pytest.mark.parametrize("statement", [
    "f = lambda: 1", "b = [x for x in a]", "b = {x for x in a}", "b = {x: 1 for x in a}",
    "b = sum(x for x in a)", "b = (c := 1)", "def f(): pass", "class C: pass", "global b",
    "with a: pass", "try:\n        pass\n    finally:\n        pass",
    "async def f(): pass",
])
def test_what_hides_a_part_of_the_state_is_refused(statement):
    with pytest.raises(CooperativeUnavailableError, match="progress of its loops"):
        rewritten(f"def k(a):\n    {statement}\n    while a[0]: pass")


@pytest.mark.parametrize("statement", [
    "x = a[0] + (yield)", "x = f(1) + (yield)", "x = (yield) + (yield)", "f(a[0], (yield))",
    "a[0] += (yield)", "a[(yield)] = a[1]", "a[(yield)]: int = f()", "x = a[0] < (yield)",
    "f(x=a[0], y=(yield))", "while a[0] and (yield): pass",
])
def test_a_stop_after_a_hidden_value_is_refused(statement):
    with pytest.raises(CooperativeUnavailableError, match="progress of its loops"):
        rewritten(f"def k(a, x):\n    {statement}")


@pytest.mark.parametrize("statement", [
    "x = (yield)", "x = (yield) + a[0]", "x += (yield)", "x = x * 2 + (yield)", "f(x, (yield))",
    "x = t.x + (yield)", "a[f(0)] = (yield)", "x: int = (yield)", "return (yield)",
    "if not (yield) == a[0]:\n        x = a[0]", "x = -x + (yield)",
])
def test_a_stop_that_hides_nothing_is_kept(statement):
    text = f"def k(a, x):\n    {statement}"
    assert rewritten(text) == unchanged(text)


def decorated(a):
    """Function that replaces another one: its source is that of the replaced one."""


decorated.__wrapped__ = kernel


@pytest.mark.parametrize("options", [{"name": "<lambda>"}, {"py_func": decorated}])
def test_the_source_of_another_function_is_refused(options):
    with pytest.raises(CooperativeUnavailableError, match="source of another function"):
        rewritten("def k(a): pass", **options)


def test_the_loops_may_be_kept():
    tree = ast.parse("def k(a):\n    while a[0]: pass").body[0]
    assert KeptLoops(source()).visit(tree) is tree
