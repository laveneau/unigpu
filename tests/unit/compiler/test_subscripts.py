"""Elements of arrays, items and literals of tuples (unit: the context and the
expressions are mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.subscripts import SubscriptVisitor
from unigpu.compiler.translators import ExpressionVisitor, Expressions
from unigpu.compiler.values import CExpression, CompileTimeObject, PointerArray, ScalarTuple
from unigpu.errors import TranslationError

from ..mocks import mock_of

A = CExpression("a", T.INT32)
B = CExpression("b", T.FLOAT32)
PAIR = ScalarTuple((A, B))
VECTOR = PointerArray("v", T.ContiguousArrayType(T.FLOAT32, 1))


@pytest.fixture
def unit():
    ctx = mock_of(FunctionContext)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return SubscriptVisitor(ctx)


@pytest.fixture
def expressions():
    return mock_of(Expressions)


def visit(unit, text, expressions):
    return unit.visit(ast.parse(text, mode="eval").body, expressions)


def test_the_subscripts_are_visited():
    assert issubclass(SubscriptVisitor, ExpressionVisitor)


def test_an_element_of_an_array_is_read_by_the_expressions(unit, expressions):
    expressions.value.return_value = VECTOR
    assert visit(unit, "v[i]", expressions) is expressions.element.return_value
    array, index, node = expressions.element.call_args.args
    assert (array, index.id, type(node)) == (VECTOR, "i", ast.Subscript)


@pytest.mark.parametrize("position, item", [(0, A), (1, B), (-1, B), (-2, A)])
def test_an_item_of_a_tuple_is_at_a_constant_position(unit, expressions, position, item):
    expressions.value.return_value = PAIR
    expressions.const_int.return_value = position
    assert visit(unit, "t[k]", expressions) is item
    assert expressions.const_int.call_args.args[1] == "a constant tuple index"


@pytest.mark.parametrize("position", [2, -3])
def test_an_item_out_of_the_tuple_is_an_error(unit, expressions, position):
    expressions.value.return_value = PAIR
    expressions.const_int.return_value = position
    with pytest.raises(TranslationError, match="tuple index out of range"):
        visit(unit, "t[k]", expressions)


@pytest.mark.parametrize("base", [A, CompileTimeObject(len)])
def test_only_arrays_and_tuples_are_indexed(unit, expressions, base):
    expressions.value.return_value = base
    with pytest.raises(TranslationError, match="only arrays and tuples can be indexed"):
        visit(unit, "x[0]", expressions)


def test_a_tuple_literal_holds_scalars(unit, expressions):
    expressions.scalar.side_effect = lambda node, *_: {"a": A, "b": B}[node.id]
    assert visit(unit, "(a, b)", expressions) == PAIR
