"""The binary operators, alone (unit: the context, its dialect, the operations, the values, the
types and the Python values of the constants are mocked)."""

import pytest

from unigpu.compiler import arithmetic
from unigpu.compiler.arithmetic import (BinaryLowering, BinaryOperation, BinaryOperators,
                                        TypedOperation)
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched, realizes
from .value_doubles import (BOOL, FLOAT32, INT32, INT64, UINT32, built, expression,
                            patched_types)


def variable(name, ty=INT32):
    return expression(name, ty)


def constant(value, ty=INT32):
    return expression(str(value), ty, True, const=value)


def operation(op, a, b, ty, weak):
    """Mock of the operation ``a op b``, whose result is an expression of type ``ty``."""
    typed = mock_of(BinaryOperation, op=op, a=a, b=b, ty=ty, weak=weak)
    typed.result.side_effect = lambda code: expression(code, ty, weak)
    return typed


@pytest.fixture
def types(monkeypatch):
    """The common type of two operands is that of the first one, unless a test says
    otherwise."""
    types = patched_types(monkeypatch, arithmetic)
    types.unify.side_effect = lambda a, b, default: (a[0], a[1] and b[1])
    return types


@pytest.fixture
def ctx():
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"lit({value})"
    dialect.ctype.side_effect = lambda ty: ty.name
    context = mock_of(FunctionContext, dialect=dialect, default_float=FLOAT32)
    context.coerce.side_effect = lambda value, ty: f"{value.code}:{ty.name}"
    context.require_helper.side_effect = lambda name, code: name
    context.error.side_effect = lambda message, node=None: TranslationError(message)
    return context


@pytest.fixture
def unit(monkeypatch, types, ctx):
    built(monkeypatch, arithmetic, CExpression)
    patched(monkeypatch, arithmetic, "TypedOperation", side_effect=operation)
    patched(monkeypatch, arithmetic, "python_value", side_effect=lambda value, ty: value)
    return BinaryLowering(ctx)


def common(types, ty, weak=False):
    """The common type of the operands is ``ty``."""
    types.unify.side_effect = None
    types.unify.return_value = (ty, weak)


def test_the_binary_lowering_and_the_operation_realize_their_interfaces():
    assert realizes(BinaryLowering, BinaryOperators)
    assert realizes(TypedOperation, BinaryOperation)


def test_an_operation_gives_its_result_in_its_type(monkeypatch):
    constructor = built(monkeypatch, arithmetic, CExpression)
    typed = TypedOperation("+", variable("a"), variable("b"), INT64, True)
    assert typed.result("code") == expression("code", INT64, True)
    constructor.assert_called_once_with("code", INT64, True)


def test_the_operands_are_unified_with_the_default_float(unit, types):
    unit.lower("+", variable("a"), constant(1))
    types.unify.assert_called_once_with((INT32, False), (INT32, True), FLOAT32)


def test_constants_are_folded(unit):
    assert unit.lower("//", constant(7), constant(2)) == \
        expression("lit(3)", INT32, True, const=3)
    arithmetic.python_value.assert_called_once_with(3, INT32)


def test_a_division_by_zero_is_not_folded(unit, ctx):
    unit.lower("//", constant(7), constant(0))
    ctx.require_helper.assert_called_once()


def test_simple_operators_coerce_to_the_common_type(unit, types):
    common(types, INT64)
    assert unit.lower("+", variable("a"), variable("b", INT64)).code == "(a:int64 + b:int64)"


def test_booleans_compute_as_integers(unit, types):
    assert unit.lower("+", variable("p", BOOL), variable("q", BOOL)) == \
        expression("(p:int32 + q:int32)", INT32)


def test_a_true_division_is_a_float_division(unit):
    assert unit.lower("/", variable("a"), variable("b")) == \
        expression("(a:float32 / b:float32)", FLOAT32)
    assert unit.lower("/", variable("a", INT64), variable("b", INT64)).code == \
        "(a:float32 / b:float32)"


@pytest.mark.parametrize("op, ty, expected", [
    ("//", UINT32, "(a:uint32 / b:uint32)"),
    ("%", UINT32, "(a:uint32 % b:uint32)"),
    ("//", FLOAT32, "floor(a:float32 / b:float32)"),
    ("%", FLOAT32, "_ug_mod_float32(a:float32, b:float32)"),
    ("//", INT32, "_ug_floordiv_int32(a:int32, b:int32)"),
    ("%", INT32, "_ug_mod_int32(a:int32, b:int32)"),
])
def test_the_divisions_have_the_semantics_of_python(unit, op, ty, expected):
    assert unit.lower(op, variable("a", ty), variable("b", ty)).code == expected


def test_a_division_by_a_power_of_two_is_a_shift_or_a_mask(unit):
    assert unit.lower("//", variable("a"), constant(8)).code == "(a:int32 >> 3)"
    assert unit.lower("%", variable("a"), constant(8)).code == "(a:int32 & 7)"


@pytest.mark.parametrize("divisor", [constant(6), constant(True, BOOL), constant(-4)])
def test_a_division_by_another_constant_calls_the_helper(unit, divisor):
    assert unit.lower("//", variable("a"), divisor).code.startswith("_ug_floordiv_int32(")


def test_the_helpers_are_written_for_their_type(unit, ctx):
    unit.lower("%", variable("a"), variable("b"))
    name, code = ctx.require_helper.call_args.args
    assert name == "_ug_mod_int32" and "int32 r = a % b;" in code


@pytest.mark.parametrize("a, b, expected", [
    (variable("x", FLOAT32), constant(2), "(x * x)"),
    (constant(3.0, FLOAT32), constant(2), "pow(3.0:float32, 2:float32)"),
    (variable("x[0]", FLOAT32), constant(2), "pow(x[0]:float32, 2:float32)"),
    (variable("x", FLOAT32), variable("y", FLOAT32), "pow(x:float32, y:float32)"),
    (variable("x"), variable("y"), "_ug_ipow_int32(x:int32, y:int32)"),
])
def test_powers(unit, a, b, expected):
    assert unit.lower("**", a, b).code == expected


def test_bitwise_operators_only_apply_to_integers(unit):
    assert unit.lower("<<", variable("a"), variable("n")).code == "(a:int32 << n)"
    assert unit.lower("&", variable("a"), variable("b")).code == "(a:int32 & b:int32)"
    with pytest.raises(TranslationError, match="operator & only applies to integers"):
        unit.lower("&", variable("a", FLOAT32), variable("b", FLOAT32))


def test_bitwise_operators_on_booleans_are_booleans(unit):
    assert unit.lower("&", variable("p", BOOL), variable("q", BOOL)) == \
        expression("(p & q)", BOOL)
