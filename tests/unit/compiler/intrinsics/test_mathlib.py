"""Math functions (unit: the call site, its context, its dialect, the values and the types are
mocked)."""

import math

import numpy as np
import pytest

from unigpu.compiler.intrinsics import mathlib
from unigpu.compiler.intrinsics.mathlib import FloatPredicate, IntegerRounding, MathFunction
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.values import CExpression

from ...mocks import mock_of
from ..value_doubles import BOOL, FLOAT32, FLOAT64, INT32, INT64, built, expression, patched_types
from .site_doubles import site

N = expression("i", INT32)
W = expression("w", INT32, weak=True)
F = expression("f", FLOAT32)
X = expression("x", FLOAT32, weak=True)


@pytest.fixture(autouse=True)
def types(monkeypatch):
    """The values built and the types are mocks."""
    built(monkeypatch, mathlib, CExpression)
    return patched_types(monkeypatch, mathlib)


def lowered(intrinsic, *values):
    call = site("f(" + ", ".join("a" for _ in values) + ")", values)
    call.ctx.dialect.math_call.side_effect = lambda name, args: f"{name}({', '.join(args)})"
    return intrinsic.lower(call)


@pytest.mark.parametrize("values, typed, common, expected", [
    ((F,), [(FLOAT32, False)], (FLOAT32, False), expression("sqrt(f)", FLOAT32)),
    ((X,), [(FLOAT32, True)], (FLOAT32, True), expression("sqrt(x)", FLOAT32, True)),
    ((N,), [(FLOAT64, True)], (FLOAT64, True), expression("sqrt(float64(i))", FLOAT64)),
    ((W,), [(FLOAT64, True)], (FLOAT64, True), expression("sqrt(float64(w))", FLOAT64)),
])
def test_a_math_function_computes_in_a_float_type(types, values, typed, common, expected):
    types.unify_all.return_value = common
    assert lowered(MathFunction("sqrt", 1), *values) == expected
    types.unify_all.assert_called_once_with(typed, FLOAT64)


def test_a_math_function_of_two_arguments_has_their_common_type(types):
    types.unify_all.return_value = (FLOAT32, False)
    assert lowered(MathFunction("pow", 2), F, W) == expression("pow(f, float32(w))", FLOAT32)
    types.unify_all.assert_called_once_with([(FLOAT32, False), (FLOAT64, True)], FLOAT64)


def test_a_math_function_checks_its_arity(types):
    types.unify_all.return_value = (FLOAT32, False)
    call = site("f(a)", (F,))
    MathFunction("atan2", 2).lower(call)
    call.expect_arity.assert_called_once_with(2)


def test_a_rounding_gives_an_int64():
    assert lowered(IntegerRounding("floor"), F) == expression("(int64)floor(f)", INT64)


def test_the_rounding_of_an_integer_is_that_integer():
    assert lowered(IntegerRounding("ceil"), N) is N


def test_a_predicate_tests_a_float():
    assert lowered(FloatPredicate("isnan"), F) == expression("((bool)isnan(f))", BOOL)


@pytest.mark.parametrize("name, value", [("isnan", False), ("isinf", False), ("isfinite", True)])
def test_a_predicate_of_an_integer_is_constant(name, value):
    assert lowered(FloatPredicate(name), N) == expression(f"{value}:bool", BOOL, const=value)


def test_the_math_functions_are_registered():
    registry = mock_of(IntrinsicRegistry)
    mathlib.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert (registered[np.arctan2].cname, registered[np.arctan2].arity) == ("atan2", 2)
    assert isinstance(registered[math.floor], IntegerRounding)
    assert isinstance(registered[np.isfinite], FloatPredicate)
