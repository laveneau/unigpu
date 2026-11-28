"""The binary operators, alone (unit: the context and its dialect are mocked)."""

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.arithmetic import (BinaryLowering, BinaryOperation, BinaryOperators,
                                        TypedOperation)
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, realizes


@pytest.fixture
def ctx():
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"lit({value})"
    dialect.ctype.side_effect = lambda ty: ty.name
    context = mock_of(FunctionContext, dialect=dialect, default_float=T.FLOAT32)
    context.coerce.side_effect = lambda value, ty: f"{value.code}:{ty.name}"
    context.require_helper.side_effect = lambda name, code: name
    context.error.side_effect = lambda message, node=None: TranslationError(message)
    return context


@pytest.fixture
def unit(ctx):
    return BinaryLowering(ctx)


def variable(name, ty=T.INT32):
    return CExpression(name, ty)


def constant(value, ty=T.INT32):
    return CExpression(str(value), ty, True, const=value)


def test_the_binary_lowering_and_the_operation_realize_their_interfaces():
    assert realizes(BinaryLowering, BinaryOperators)
    assert realizes(TypedOperation, BinaryOperation)


def test_an_operation_gives_its_result_in_its_type():
    operation = TypedOperation("+", variable("a"), variable("b"), T.INT64, True)
    assert operation.result("code") == CExpression("code", T.INT64, True)


def test_constants_are_folded(unit):
    folded = unit.lower("//", constant(7), constant(2))
    assert (folded.code, folded.const, folded.ty, folded.weak) == ("lit(3)", 3, T.INT32, True)


def test_a_division_by_zero_is_not_folded(unit, ctx):
    unit.lower("//", constant(7), constant(0))
    ctx.require_helper.assert_called_once()


def test_simple_operators_coerce_to_the_common_type(unit):
    assert unit.lower("+", variable("a"), variable("b", T.INT64)).code == "(a:int64 + b:int64)"


def test_a_true_division_is_a_float_division(unit):
    assert unit.lower("/", variable("a"), variable("b")) == \
        CExpression("(a:float32 / b:float32)", T.FLOAT32)


@pytest.mark.parametrize("op, ty, expected", [
    ("//", T.UINT32, "(a:uint32 / b:uint32)"),
    ("%", T.UINT32, "(a:uint32 % b:uint32)"),
    ("//", T.FLOAT32, "floor(a:float32 / b:float32)"),
    ("%", T.FLOAT32, "_ug_mod_float32(a:float32, b:float32)"),
    ("//", T.INT32, "_ug_floordiv_int32(a:int32, b:int32)"),
    ("%", T.INT32, "_ug_mod_int32(a:int32, b:int32)"),
])
def test_the_divisions_have_the_semantics_of_python(unit, op, ty, expected):
    assert unit.lower(op, variable("a", ty), variable("b", ty)).code == expected


def test_a_division_by_a_power_of_two_is_a_shift_or_a_mask(unit):
    assert unit.lower("//", variable("a"), constant(8)).code == "(a:int32 >> 3)"
    assert unit.lower("%", variable("a"), constant(8)).code == "(a:int32 & 7)"


def test_the_helpers_are_written_for_their_type(unit, ctx):
    unit.lower("%", variable("a"), variable("b"))
    name, code = ctx.require_helper.call_args.args
    assert name == "_ug_mod_int32" and "int32 r = a % b;" in code


@pytest.mark.parametrize("a, b, expected", [
    (variable("x", T.FLOAT32), constant(2), "(x * x)"),
    (variable("x", T.FLOAT32), variable("y", T.FLOAT32), "pow(x:float32, y:float32)"),
    (variable("x"), variable("y"), "_ug_ipow_int32(x:int32, y:int32)"),
])
def test_powers(unit, a, b, expected):
    assert unit.lower("**", a, b).code == expected


def test_bitwise_operators_only_apply_to_integers(unit):
    assert unit.lower("<<", variable("a"), variable("n")).code == "(a:int32 << n)"
    assert unit.lower("&", variable("a"), variable("b")).code == "(a:int32 & b:int32)"
    with pytest.raises(TranslationError, match="operator & only applies to integers"):
        unit.lower("&", variable("a", T.FLOAT32), variable("b", T.FLOAT32))


def test_bitwise_operators_on_booleans_are_booleans(unit):
    assert unit.lower("&", variable("p", T.BOOL), variable("q", T.BOOL)) == \
        CExpression("(p & q)", T.BOOL)
