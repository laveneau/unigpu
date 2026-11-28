"""``for`` loops over a ``range`` (unit: context and statements mocked)."""

import builtins

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.loops import LoopCounter, RangeCounter, RangeLoopVisitor
from unigpu.compiler.scope import Variable
from unigpu.compiler.translators import StatementVisitor
from unigpu.compiler.values import CExpression, CompileTimeObject
from unigpu.errors import TranslationError

from ..mocks import mock_of, realizes
from .statement_doubles import context, statement, statements

RANGE = CompileTimeObject(builtins.range)


@pytest.fixture
def log():
    return []


@pytest.fixture
def ctx(log):
    """Context where ``i`` is a local ``int32``, and ``n`` never changes."""
    ctx = context(log, default_float=T.FLOAT64, invariant_names=frozenset({"n"}))
    ctx.scope.variable.return_value = mock_of(Variable, ty=T.INT32, parameter=False)
    ctx.scope.assign.return_value = False
    return ctx


def translate(text, ctx, log, values=None):
    values = {"range": RANGE, "n": CExpression("n", T.INT32), **(values or {})}
    RangeLoopVisitor(ctx).visit(statement(text), statements(log, values))


def constant(value):
    return CExpression(str(value), T.INT32, weak=True, const=value)


def test_the_range_loops_are_visited():
    assert issubclass(RangeLoopVisitor, StatementVisitor)
    assert realizes(RangeCounter, LoopCounter)


@pytest.mark.parametrize("step, header", [
    (None, "for (i = 0; i < n; i++)"),
    (constant(1), "for (i = 0; i < n; i++)"),
    (constant(2), "for (i = 0; i < n; i += 2)"),
    (constant(-1), "for (i = 0; i > n; i += -1)"),
    (CExpression("s", T.INT32), "for (i = 0; (s > 0) ? (i < n) : (i > n); i += s)"),
])
def test_the_counter_goes_in_the_direction_of_the_step(step, header):
    increment = "" if step is None else step.code
    assert RangeCounter("i", T.INT32, "n").header("i = 0", step, increment) == header


@pytest.mark.parametrize("text, header", [
    ("for i in range(n):\n    x = i", "for (i = 0; i < n; i++)"),
    ("for i in range(1, n):\n    x = i", "for (i = 1; i < n; i++)"),
    ("for i in range(1, n, 3):\n    x = i", "for (i = 1; i < n; i += 3)"),
])
def test_a_loop_counts_over_its_range(text, header, ctx, log):
    translate(text, ctx, log, {"1": constant(1), "3": constant(3)})
    assert log == [("loop", header, "x = i")]


def test_the_loop_variable_is_declared_for_its_bounds(ctx, log):
    translate("for i in range(m):\n    pass", ctx, log, {"m": CExpression("m", T.INT64)})
    ctx.scope.assign.assert_called_once_with("i", T.INT64, False)
    ctx.mark_assigned.assert_called_once_with("i")
    ctx.mark_changed.assert_not_called()
    assert log == [("block", ""), ("line", "int32 _ug_stop0 = int32(m);"),
                   ("loop", "for (i = 0; i < _ug_stop0; i++)", "pass"), ("end", "")]


def test_a_boolean_bound_counts_in_int32(ctx, log):
    ctx.scope.assign.return_value = True
    translate("for i in range(b):\n    pass", ctx, log, {"b": CExpression("b", T.BOOL)})
    ctx.scope.assign.assert_called_once_with("i", T.INT32, False)
    ctx.mark_changed.assert_called_once_with()


def test_a_bound_that_may_change_is_evaluated_once(ctx, log):
    translate("for i in range(m):\n    pass", ctx, log)
    assert log == [("block", ""), ("line", "int32 _ug_stop0 = m;"),
                   ("loop", "for (i = 0; i < _ug_stop0; i++)", "pass"), ("end", "")]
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
def test_unsupported_loops(text, message, ctx, log):
    with pytest.raises(TranslationError, match=message):
        translate(text, ctx, log, {"0": constant(0), "f": CompileTimeObject(len)})


def test_a_parameter_is_not_a_loop_variable(ctx, log):
    ctx.scope.variable.return_value = mock_of(Variable, ty=T.INT32, parameter=True)
    with pytest.raises(TranslationError, match="a parameter cannot be used as a loop variable"):
        translate("for i in range(n):\n    pass", ctx, log)


def test_a_new_loop_variable_is_not_a_parameter(ctx, log):
    ctx.scope.variable.side_effect = [None, mock_of(Variable, ty=T.INT32, parameter=False)]
    translate("for i in range(n):\n    pass", ctx, log)
    assert log == [("loop", "for (i = 0; i < n; i++)", "pass")]
