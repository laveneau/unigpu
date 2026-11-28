"""Unary, comparison and logical operators lowered to C (unit: the context, its dialect
and the binary operators are mocked)."""

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.arithmetic import BinaryOperators
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.operators import OperatorLowering
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of

INT = CExpression("i", T.INT32)
FLOAT = CExpression("f", T.FLOAT32)
FLAG = CExpression("b", T.BOOL)


@pytest.fixture
def unit():
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"{value}:{ty}"
    ctx = mock_of(FunctionContext, dialect=dialect, default_float=T.FLOAT64)
    ctx.coerce.side_effect = lambda expr, ty: expr.code if expr.ty == ty else f"{ty}({expr.code})"
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return OperatorLowering(ctx, mock_of(BinaryOperators))


def constant(value, ty=T.INT32, weak=True):
    return CExpression(str(value), ty, weak, const=value)


def test_a_negation_keeps_the_type(unit):
    assert unit.negate(FLOAT) == CExpression("(-f)", T.FLOAT32)


def test_a_negated_boolean_is_an_integer(unit):
    assert unit.negate(FLAG) == CExpression("(-int32(b))", T.INT32)


def test_a_negated_constant_stays_constant(unit):
    assert unit.negate(constant(3)) == CExpression("-3:int32", T.INT32, True, const=-3)


def test_not_gives_a_boolean(unit):
    assert unit.logical_not(INT) == CExpression("(!i)", T.BOOL)
    assert unit.logical_not(constant(0)) == CExpression("(!0)", T.BOOL, const=True)


def test_an_inversion_applies_to_integers(unit):
    assert unit.invert(INT) == CExpression("(~i)", T.INT32)
    assert unit.invert(FLAG) == CExpression("(~int32(b))", T.INT32)
    with pytest.raises(TranslationError, match="~ only applies to integers"):
        unit.invert(FLOAT)


def test_a_comparison_is_done_in_the_common_type(unit):
    assert unit.compare("<", INT, FLOAT) == CExpression("(float32(i) < f)", T.BOOL)


@pytest.mark.parametrize("joiner, code", [(" && ", "((a) && (b))"), (" || ", "((a) || (b))")])
def test_a_conjunction_joins_its_parts(unit, joiner, code):
    parts = [CExpression("(a)", T.BOOL), CExpression("(b)", T.BOOL)]
    assert unit.conjunction(parts, joiner) == CExpression(code, T.BOOL)


def test_a_conjunction_of_one_part_is_that_part(unit):
    assert unit.conjunction([CExpression("(a)", T.BOOL)]) == CExpression("(a)", T.BOOL)


def test_a_conditional_has_the_common_type_of_its_branches(unit):
    assert unit.conditional(FLAG, INT, constant(2)) == CExpression("(b ? i : 2)", T.INT32)
    assert unit.conditional(FLAG, INT, FLOAT) == CExpression("(b ? float32(i) : f)", T.FLOAT32)


def test_a_conditional_between_booleans_is_a_boolean(unit):
    flag = CExpression("c", T.BOOL)
    assert unit.conditional(FLAG, flag, constant(True, T.BOOL)) == \
        CExpression("(b ? c : True)", T.BOOL)
