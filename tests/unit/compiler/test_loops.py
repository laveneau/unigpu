"""``for`` loops over a ``range`` (unit: the context, the statements, the values, the types,
the counter of the loop, the C names and the text functions are mocked)."""

import builtins

import pytest

from unigpu.compiler import loops
from unigpu.compiler.loops import LoopCounter, RangeCounter, RangeLoopVisitor
from unigpu.compiler.scope import Variable
from unigpu.compiler.translators import StatementVisitor
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched, realizes
from .statement_doubles import context, statement, statements
from .value_doubles import BOOL, FLOAT64, INT32, INT64, built, expression, patched_types, static

RANGE = static(builtins.range)


def constant(value):
    return expression(str(value), INT32, weak=True, const=value)


@pytest.mark.parametrize("step, header", [
    (None, "for (i = 0; i < n; i++)"),
    (constant(1), "for (i = 0; i < n; i++)"),
    (constant(2), "for (i = 0; i < n; i += 2)"),
    (constant(-1), "for (i = 0; i > n; i += -1)"),
    (expression("s", INT32), "for (i = 0; (s > 0) ? (i < n) : (i > n); i += s)"),
])
def test_the_counter_goes_in_the_direction_of_the_step(step, header):
    increment = "" if step is None else step.code
    assert RangeCounter("i", INT32, "n").header("i = 0", step, increment) == header


@pytest.fixture
def log():
    return []


@pytest.fixture
def types(monkeypatch):
    types = patched_types(monkeypatch, loops)
    types.unify_all.return_value = (INT32, False)
    return types


@pytest.fixture
def counter(monkeypatch):
    """The counter of the loop: its header shows what it is given."""
    def counter(var, ty, stop):
        counted = mock_of(LoopCounter, var=var, ty=ty, stop=stop)
        counted.header.side_effect = lambda init, step, increment: \
            f"for ({init}; {var} to {stop}; {increment or '++'})"
        return counted
    return patched(monkeypatch, loops, "RangeCounter", side_effect=counter)


@pytest.fixture(autouse=True)
def text_functions(monkeypatch):
    """The C names and the text functions: names are kept, outer parentheses removed."""
    built(monkeypatch, loops, CExpression)
    patched(monkeypatch, loops, "c_identifier", side_effect=lambda name: f"{name}_")
    patched(monkeypatch, loops, "is_identifier", side_effect=str.isidentifier)
    patched(monkeypatch, loops, "strip_parens",
            side_effect=lambda code: code[1:-1] if code.startswith("(") else code)


@pytest.fixture
def ctx(log):
    """Context where ``i`` is a local ``int32``, and ``n`` never changes."""
    ctx = context(log, default_float=FLOAT64, invariant_names=frozenset({"n"}))
    ctx.scope.variable.return_value = mock_of(Variable, ty=INT32, parameter=False)
    ctx.assign.return_value = INT32
    return ctx


def translate(text, ctx, log, values=None):
    values = {"range": RANGE, "n": expression("n", INT32), **(values or {})}
    RangeLoopVisitor(ctx).visit(statement(text), statements(log, values))


def test_the_range_loops_are_visited():
    assert issubclass(RangeLoopVisitor, StatementVisitor)
    assert realizes(RangeCounter, LoopCounter)


@pytest.mark.parametrize("text, header", [
    ("for i in range(n):\n    x = i", "for (i_ = 0; i_ to n; ++)"),
    ("for i in range(1, n):\n    x = i", "for (i_ = 1; i_ to n; ++)"),
    ("for i in range(1, n, 3):\n    x = i", "for (i_ = 1; i_ to n; 3)"),
])
def test_a_loop_counts_over_its_range(text, header, ctx, log, types, counter):
    translate(text, ctx, log, {"1": constant(1), "3": constant(3)})
    assert log == [("loop", header, "x = i")]
    counter.assert_called_once_with("i_", INT32, "n")


def test_a_range_without_start_counts_from_zero(ctx, log, types):
    translate("for i in range(n):\n    pass", ctx, log)
    (start, weak), (stop, _) = types.unify_all.call_args.args[0]
    assert (start, weak, stop) == (INT32, True, INT32)
    assert types.unify_all.call_args.args[1] is FLOAT64


def test_the_loop_variable_is_declared_for_its_bounds(ctx, log, types, counter):
    types.unify_all.return_value = (INT64, False)
    translate("for i in range(m):\n    pass", ctx, log, {"m": expression("m", INT64)})
    ctx.assign.assert_called_once_with("i", INT64, False)


def test_a_boolean_bound_counts_in_int32(ctx, log, types, counter):
    types.unify_all.return_value = (BOOL, False)
    translate("for i in range(b):\n    pass", ctx, log, {"b": expression("b", BOOL)})
    ctx.assign.assert_called_once_with("i", INT32, False)


def test_a_bound_that_may_change_is_evaluated_once(ctx, log, types, counter):
    translate("for i in range(m):\n    pass", ctx, log)
    assert log == [("block", ""), ("line", "int32 _ug_stop0 = m;"),
                   ("loop", "for (i_ = 0; i_ to _ug_stop0; ++)", "pass"), ("end", "")]
    ctx.temporary.assert_called_once_with("_ug_stop")


@pytest.mark.parametrize("text, message", [
    ("for i in range(n):\n    pass\nelse:\n    pass", r"for \.\.\. else is not supported"),
    ("for i in f(n):\n    pass", "only \"for i in range"),
    ("for i in a:\n    pass", "only \"for i in range"),
    ("for i in range():\n    pass", "range\\(\\) expects 1 to 3 arguments"),
    ("for i in range(1, 2, 3, 4):\n    pass", "range\\(\\) expects 1 to 3 arguments"),
    ("for i in range(n, step=2):\n    pass", "range\\(\\) expects 1 to 3 arguments"),
    ("for a[0] in range(n):\n    pass", "the loop variable must be a plain name"),
    ("for i in range(0, n, 0):\n    pass", "the step of range\\(\\) cannot be zero"),
])
def test_unsupported_loops(text, message, ctx, log, types, counter):
    with pytest.raises(TranslationError, match=message):
        translate(text, ctx, log, {"0": constant(0), "f": static(len)})


def test_a_parameter_is_not_a_loop_variable(ctx, log, types, counter):
    ctx.scope.variable.return_value = mock_of(Variable, ty=INT32, parameter=True)
    with pytest.raises(TranslationError, match="a parameter cannot be used as a loop variable"):
        translate("for i in range(n):\n    pass", ctx, log)


def test_a_new_loop_variable_is_not_a_parameter(ctx, log, types, counter):
    ctx.scope.variable.return_value = None
    translate("for i in range(n):\n    pass", ctx, log)
    assert log == [("loop", "for (i_ = 0; i_ to n; ++)", "pass")]
