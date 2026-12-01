"""The visitor of the operations delegates the operators (unit: the context, the
sub-expressions, their values and the operators are mocked)."""

import ast

import pytest

from unigpu.compiler.context import FunctionContext
from unigpu.compiler.operations import OperatorVisitor, binary_operator
from unigpu.compiler.operators import Operators
from unigpu.compiler.translators import Expressions
from unigpu.errors import TranslationError

from ..mocks import mock_of
from .value_doubles import INT32
from .value_doubles import expression as c_expression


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
def ctx():
    ctx = mock_of(FunctionContext)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ctx


@pytest.fixture
def unit(ctx, operators):
    return OperatorVisitor(ctx, operators)


def expression(text):
    return ast.parse(text, mode="eval").body


def operations(symbol):
    """The operation and the augmented assignment with an operator."""
    return [expression(f"1 {symbol} 2"), ast.parse(f"x {symbol}= 2").body[0]]


def literal(value):
    return c_expression(str(value), INT32, True, const=value)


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


@pytest.mark.parametrize("symbol", [
    "+", "-", "*", "/", "//", "%", "**", "&", "|", "^", "<<", ">>"])
def test_an_operator_is_found_by_its_symbol(ctx, symbol):
    assert [binary_operator(node, ctx) for node in operations(symbol)] == [symbol] * 2
    ctx.error.assert_not_called()


@pytest.mark.parametrize("node", operations("@"))
def test_a_matrix_product_is_an_error_at_its_node(ctx, node):
    with pytest.raises(TranslationError, match=r"unsupported operator \(@: matrix product\)"):
        binary_operator(node, ctx)
    assert ctx.error.call_args.args[1] is node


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
