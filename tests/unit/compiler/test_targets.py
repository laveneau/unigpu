"""Targets of the assignments (unit: the context, the expressions, the values, the C names and
the removal of the parentheses are mocked)."""

import ast

import pytest

from unigpu.compiler import targets
from unigpu.compiler.targets import Targets, TargetStore
from unigpu.compiler.translators import Expressions
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched
from .statement_doubles import context
from .value_doubles import (FLOAT32, INT32, INT64, array, array_type, built, expression,
                            scalars, static, void)

X = expression("x0", INT32)


@pytest.fixture(autouse=True)
def text_functions(monkeypatch):
    """The C names are those of Python, the outer parentheses are removed."""
    built(monkeypatch, targets, CExpression)
    patched(monkeypatch, targets, "c_identifier", side_effect=lambda name: name)
    patched(monkeypatch, targets, "strip_parens",
            side_effect=lambda code: code[1:-1] if code.startswith("(") else code)


@pytest.fixture
def log():
    return []


@pytest.fixture
def ctx(log):
    """Context where every variable is an ``int64``."""
    ctx = context(log)
    ctx.assign.return_value = INT64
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
    ctx.assign.assert_called_once_with("x", INT32, False)
    assert log == [("line", "x = int64(x0);")]


def test_an_array_is_bound_to_its_name(unit, ctx, log):
    bound = array("a", array_type(FLOAT32))
    unit.assign(target("b"), bound, None)
    ctx.scope.bind_array.assert_called_once_with("b", bound)
    assert log == []


@pytest.mark.parametrize("value, message", [
    (scalars((X, X)), "a tuple cannot be assigned to a single variable"),
    (void("f()"), "value that cannot be assigned"),
    (static(len), "value that cannot be assigned"),
])
def test_values_that_cannot_be_assigned(unit, value, message):
    with pytest.raises(TranslationError, match=message):
        unit.assign(target("x"), value, None)


def test_a_tuple_is_unpacked_item_by_item(unit, log):
    unit.assign(target("x, y"), scalars((X, expression("y0", INT64))), target("t"))
    assert log == [("line", "x = int64(x0);"), ("line", "y = y0;")]


@pytest.mark.parametrize("value, message", [
    (X, "unpacking of a value that is not a tuple"),
    (scalars((X,)), "unpacking: 2 targets for 1 values"),
])
def test_unpacking_needs_a_tuple_of_the_same_length(unit, value, message):
    with pytest.raises(TranslationError, match=message):
        unit.assign(target("x, y"), value, None)


def test_a_swap_copies_the_values_that_read_a_target(unit, log):
    items = (expression("y", INT64), expression("x + 1", INT64), expression("2", INT64, const=2))
    unit.assign(target("x, y, z"), scalars(items), target("y, x + 1, 2"))
    assert log == [("line", "int64 _ug_t0 = y;"), ("line", "int64 _ug_t0 = x + 1;"),
                   ("line", "x = _ug_t0;"), ("line", "y = _ug_t0;"), ("line", "z = 2;")]


def test_an_element_is_stored_in_its_array(unit, expressions, log):
    expressions.value.return_value = expression("a[i]", FLOAT32, lvalue=True)
    unit.store(target("a[i]"), X, "+")
    assert log == [("line", "a[i] += float32(x0);")]


def test_a_constant_element_cannot_be_modified(unit, expressions):
    expressions.value.return_value = expression("c[i]", FLOAT32)
    with pytest.raises(TranslationError, match="this element cannot be modified"):
        unit.store(target("c[i]"), X)


def test_only_names_and_elements_are_stored(unit):
    with pytest.raises(TranslationError, match="unsupported assignment target"):
        unit.store(target("a.b"), X)
