"""The visitor of the operations delegates the operators (unit: the context, the
sub-expressions and the operators are mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.arithmetic import BinaryOperators
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.operations import OperatorVisitor
from unigpu.compiler.operators import OperatorLowering, Operators
from unigpu.compiler.translators import Expressions
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of


@pytest.fixture
def operators():
    return mock_of(Operators)


@pytest.fixture
def expressions():
    """Sub-expressions are literals: their value is that of their node."""
    translator = mock_of(Expressions)
    translator.scalar.side_effect = lambda node, what="": literal(node.value)
    return translator


@pytest.fixture
def unit(operators):
    ctx = mock_of(FunctionContext)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return OperatorVisitor(ctx, operators)


def expression(text):
    return ast.parse(text, mode="eval").body


def literal(value):
    return CExpression(str(value), T.INT32, True, const=value)


def test_the_operator_lowering_realizes_the_operators():
    assert issubclass(OperatorLowering, Operators)


def test_the_operator_lowering_delegates_the_binary_operators():
    binary = mock_of(BinaryOperators)
    lowering = OperatorLowering(mock_of(FunctionContext, dialect=mock_of(Dialect)), binary)
    assert lowering.binary("+", literal(1), literal(2)) is binary.lower.return_value
    binary.lower.assert_called_once_with("+", literal(1), literal(2))


@pytest.mark.parametrize("text, method, arguments", [
    ("1 + 2", "binary", ("+", literal(1), literal(2))),
    ("1 // 2", "binary", ("//", literal(1), literal(2))),
    ("-1", "negate", (literal(1),)),
    ("not 1", "logical_not", (literal(1),)),
    ("~1", "invert", (literal(1),)),
    ("1 if 2 else 3", "conditional", (literal(2), literal(1), literal(3))),
])
def test_each_operator_is_delegated(unit, operators, expressions, text, method, arguments):
    delegate = getattr(operators, method)
    assert unit.visit(expression(text), expressions) is delegate.return_value
    delegate.assert_called_once_with(*arguments)


def test_a_chained_comparison_is_a_conjunction_of_comparisons(unit, operators, expressions):
    operators.compare.side_effect = ["first", "second"]
    assert unit.visit(expression("1 < 2 <= 3"), expressions) is \
        operators.conjunction.return_value
    assert [c.args for c in operators.compare.call_args_list] == [
        ("<", literal(1), literal(2)), ("<=", literal(2), literal(3))]
    operators.conjunction.assert_called_once_with(["first", "second"])


def test_a_boolean_operation_is_a_conjunction_of_its_operands(unit, operators, expressions):
    unit.visit(expression("1 or 2"), expressions)
    operators.conjunction.assert_called_once_with([literal(1), literal(2)], " || ")


def test_a_unary_plus_is_its_operand(unit, expressions):
    assert unit.visit(expression("+1"), expressions) == literal(1)


@pytest.mark.parametrize("text, message", [
    ("1 @ 2", r"unsupported operator \(@: matrix product\)"),
    ("1 is 2", r"unsupported comparison \(is, in...\)"),
    ("1 < 2 in 3", r"unsupported comparison \(is, in...\)"),
])
def test_other_operators_are_not_supported(unit, expressions, text, message):
    with pytest.raises(TranslationError, match=message):
        unit.visit(expression(text), expressions)
