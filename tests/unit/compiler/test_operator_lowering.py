"""Unary, comparison and logical operators lowered to C (unit: the context, its dialect, the
binary operators, the values, the types and the Python values of the constants are mocked)."""

import pytest

from unigpu.compiler import operators
from unigpu.compiler.arithmetic import BinaryOperators
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.operators import OperatorLowering, Operators
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched
from .value_doubles import BOOL, FLOAT32, FLOAT64, INT32, built, expression, patched_types

INT = expression("i", INT32)
FLOAT = expression("f", FLOAT32)
FLAG = expression("b", BOOL)


@pytest.fixture
def types(monkeypatch):
    """The values are mocks; the Python value of a constant is the constant itself."""
    built(monkeypatch, operators, CExpression)
    patched(monkeypatch, operators, "python_value", side_effect=lambda value, ty: value)
    return patched_types(monkeypatch, operators)


@pytest.fixture
def binary():
    return mock_of(BinaryOperators)


@pytest.fixture
def unit(types, binary):
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"{value}:{ty}"
    ctx = mock_of(FunctionContext, dialect=dialect, default_float=FLOAT64)
    ctx.coerce.side_effect = lambda expr, ty: expr.code if expr.ty is ty else f"{ty}({expr.code})"
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return OperatorLowering(ctx, binary)


def constant(value, ty=INT32, weak=True):
    return expression(str(value), ty, weak, const=value)


def test_the_operator_lowering_realizes_the_operators():
    assert issubclass(OperatorLowering, Operators)


def test_the_binary_operators_are_delegated(unit, binary):
    assert unit.binary("+", INT, FLOAT) is binary.lower.return_value
    binary.lower.assert_called_once_with("+", INT, FLOAT)


def test_a_negation_keeps_the_type(unit):
    assert unit.negate(FLOAT) == expression("(-f)", FLOAT32)


def test_a_negated_boolean_is_an_integer(unit):
    assert unit.negate(FLAG) == expression("(-int32(b))", INT32)


def test_a_negated_constant_stays_constant(unit):
    assert unit.negate(constant(3)) == expression("-3:int32", INT32, True, const=-3)
    operators.python_value.assert_called_once_with(3, INT32)


def test_not_gives_a_boolean(unit):
    assert unit.logical_not(INT) == expression("(!i)", BOOL)
    assert unit.logical_not(constant(0)) == expression("(!0)", BOOL, const=True)


def test_an_inversion_applies_to_integers(unit):
    assert unit.invert(INT) == expression("(~i)", INT32)
    assert unit.invert(FLAG) == expression("(~int32(b))", INT32)
    with pytest.raises(TranslationError, match="~ only applies to integers"):
        unit.invert(FLOAT)


def test_a_comparison_is_done_in_the_common_type(unit, types):
    types.unify.return_value = (FLOAT32, False)
    assert unit.compare("<", INT, FLOAT) == expression("(float32(i) < f)", BOOL)
    types.unify.assert_called_once_with((INT32, False), (FLOAT32, False), FLOAT64)


@pytest.mark.parametrize("joiner, code", [(" && ", "((a) && (b))"), (" || ", "((a) || (b))")])
def test_a_conjunction_joins_its_parts(unit, joiner, code):
    parts = [expression("(a)", BOOL), expression("(b)", BOOL)]
    assert unit.conjunction(parts, joiner) == expression(code, BOOL)


def test_a_conjunction_of_one_part_is_that_part(unit):
    assert unit.conjunction([expression("(a)", BOOL)]) == expression("(a)", BOOL)


@pytest.mark.parametrize("branch, common, code", [
    (constant(2), (INT32, False), "(b ? i : 2)"),
    (FLOAT, (FLOAT32, False), "(b ? float32(i) : f)"),
])
def test_a_conditional_has_the_common_type_of_its_branches(unit, types, branch, common, code):
    types.unify.return_value = common
    assert unit.conditional(FLAG, INT, branch) == expression(code, common[0])
    types.unify.assert_called_once_with((INT32, False), (branch.ty, branch.weak), FLOAT64)


def test_a_conditional_between_booleans_is_a_boolean(unit, types):
    types.unify.return_value = (INT32, True)
    flag = expression("c", BOOL)
    assert unit.conditional(FLAG, flag, constant(True, BOOL)) == \
        expression("(b ? c : True)", BOOL, True)
