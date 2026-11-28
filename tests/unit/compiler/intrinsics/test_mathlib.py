"""Math functions (unit: the call site, its context and its dialect are mocked)."""

import math

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.intrinsics import mathlib
from unigpu.compiler.intrinsics.mathlib import FloatPredicate, IntegerRounding, MathFunction
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.values import CExpression

from ...mocks import mock_of
from .site_doubles import site

N = CExpression("i", T.INT32)
W = CExpression("w", T.INT32, weak=True)
F = CExpression("f", T.FLOAT32)
X = CExpression("x", T.FLOAT32, weak=True)


def lowered(intrinsic, *values):
    call = site("f(" + ", ".join("a" for _ in values) + ")", values)
    call.ctx.dialect.math_call.side_effect = lambda name, args: f"{name}({', '.join(args)})"
    return intrinsic.lower(call)


@pytest.mark.parametrize("values, expected", [
    ((F,), CExpression("sqrt(f)", T.FLOAT32)),
    ((X,), CExpression("sqrt(x)", T.FLOAT32, True)),
    ((N,), CExpression("sqrt(float64(i))", T.FLOAT64)),
    ((W,), CExpression("sqrt(float64(w))", T.FLOAT64)),
])
def test_a_math_function_computes_in_a_float_type(values, expected):
    assert lowered(MathFunction("sqrt", 1), *values) == expected


def test_a_math_function_of_two_arguments_has_their_common_type():
    assert lowered(MathFunction("pow", 2), F, W) == CExpression("pow(f, float32(w))", T.FLOAT32)


def test_a_math_function_checks_its_arity():
    call = site("f(a)", (F,))
    MathFunction("atan2", 2).lower(call)
    call.expect_arity.assert_called_once_with(2)


def test_a_rounding_gives_an_int64():
    assert lowered(IntegerRounding("floor"), F) == CExpression("(int64)floor(f)", T.INT64)


def test_the_rounding_of_an_integer_is_that_integer():
    assert lowered(IntegerRounding("ceil"), N) is N


def test_a_predicate_tests_a_float():
    assert lowered(FloatPredicate("isnan"), F) == CExpression("((bool)isnan(f))", T.BOOL)


@pytest.mark.parametrize("name, value", [("isnan", False), ("isinf", False), ("isfinite", True)])
def test_a_predicate_of_an_integer_is_constant(name, value):
    assert lowered(FloatPredicate(name), N) == CExpression(f"{value}:bool", T.BOOL, const=value)


def test_the_math_functions_are_registered():
    registry = mock_of(IntrinsicRegistry)
    mathlib.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert (registered[np.arctan2].cname, registered[np.arctan2].arity) == ("atan2", 2)
    assert isinstance(registered[math.floor], IntegerRounding)
    assert isinstance(registered[np.isfinite], FloatPredicate)
