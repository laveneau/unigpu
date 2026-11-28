"""Targets of the assignments (unit: context and expressions mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.scope import Variable
from unigpu.compiler.targets import Targets, TargetStore
from unigpu.compiler.translators import Expressions
from unigpu.compiler.values import (CExpression, CompileTimeObject, PointerArray,
                                    ScalarTuple, VoidCall)
from unigpu.errors import TranslationError

from ..mocks import mock_of
from .statement_doubles import context

X = CExpression("x0", T.INT32)


@pytest.fixture
def log():
    return []


@pytest.fixture
def ctx(log):
    """Context where every variable is an ``int64``."""
    ctx = context(log)
    ctx.scope.variable.return_value = mock_of(Variable, ty=T.INT64, parameter=False)
    ctx.scope.assign.return_value = False
    return ctx


@pytest.fixture
def expressions():
    return mock_of(Expressions)


@pytest.fixture
def unit(ctx, expressions):
    return TargetStore(ctx, expressions)


def target(text):
    return ast.parse(text, mode="eval").body


def test_the_target_store_realizes_the_targets():
    assert issubclass(TargetStore, Targets)


def test_a_scalar_is_stored_in_its_variable(unit, ctx, log):
    unit.assign(target("x"), X, None)
    ctx.scope.assign.assert_called_once_with("x", T.INT32, False)
    ctx.mark_assigned.assert_called_once_with("x")
    ctx.mark_changed.assert_not_called()
    assert log == [("line", "x = int64(x0);")]


def test_a_new_type_needs_another_pass(unit, ctx):
    ctx.scope.assign.return_value = True
    unit.assign(target("x"), X, None)
    ctx.mark_changed.assert_called_once_with()


def test_an_array_is_bound_to_its_name(unit, ctx, log):
    array = PointerArray("a", T.ContiguousArrayType(T.FLOAT32, 1))
    unit.assign(target("b"), array, None)
    ctx.scope.bind_array.assert_called_once_with("b", array)
    assert log == []


@pytest.mark.parametrize("value, message", [
    (ScalarTuple((X, X)), "a tuple cannot be assigned to a single variable"),
    (VoidCall("f()"), "value that cannot be assigned"),
    (CompileTimeObject(len), "value that cannot be assigned"),
])
def test_values_that_cannot_be_assigned(unit, value, message):
    with pytest.raises(TranslationError, match=message):
        unit.assign(target("x"), value, None)


def test_a_tuple_is_unpacked_item_by_item(unit, log):
    unit.assign(target("x, y"), ScalarTuple((X, CExpression("y0", T.INT64))), target("t"))
    assert log == [("line", "x = int64(x0);"), ("line", "y = y0;")]


@pytest.mark.parametrize("value, message", [
    (X, "unpacking of a value that is not a tuple"),
    (ScalarTuple((X,)), "unpacking: 2 targets for 1 values"),
])
def test_unpacking_needs_a_tuple_of_the_same_length(unit, value, message):
    with pytest.raises(TranslationError, match=message):
        unit.assign(target("x, y"), value, None)


def test_a_swap_copies_the_values_that_read_a_target(unit, log):
    items = (CExpression("y", T.INT64), CExpression("x + 1", T.INT64),
             CExpression("2", T.INT64, const=2))
    unit.assign(target("x, y, z"), ScalarTuple(items), target("y, x + 1, 2"))
    assert log == [("line", "int64 _ug_t0 = y;"), ("line", "int64 _ug_t0 = x + 1;"),
                   ("line", "x = _ug_t0;"), ("line", "y = _ug_t0;"), ("line", "z = 2;")]


def test_an_element_is_stored_in_its_array(unit, expressions, log):
    expressions.value.return_value = CExpression("a[i]", T.FLOAT32, lvalue=True)
    unit.store(target("a[i]"), X, "+")
    assert log == [("line", "a[i] += float32(x0);")]


def test_a_constant_element_cannot_be_modified(unit, expressions):
    expressions.value.return_value = CExpression("c[i]", T.FLOAT32)
    with pytest.raises(TranslationError, match="this element cannot be modified"):
        unit.store(target("c[i]"), X)


def test_only_names_and_elements_are_stored(unit):
    with pytest.raises(TranslationError, match="unsupported assignment target"):
        unit.store(target("a.b"), X)
