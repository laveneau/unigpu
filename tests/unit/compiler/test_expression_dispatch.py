"""The expression translator gives each kind of node to its visitor (unit: visitors mocked)."""

import ast

import pytest

from unigpu.compiler.context import FunctionContext
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.translators import ExpressionVisitor
from unigpu.errors import TranslationError

from ..mocks import mock_of


@pytest.fixture
def visitor():
    return mock_of(ExpressionVisitor, node_types=(ast.Name, ast.Constant))


@pytest.fixture
def unit(visitor):
    ctx = mock_of(FunctionContext)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ExpressionTranslator(ctx, [visitor])


def test_a_node_is_translated_by_the_visitor_of_its_kind(unit, visitor):
    node = ast.Name("x", ast.Load())
    assert unit.value(node) is visitor.visit.return_value
    visitor.visit.assert_called_once_with(node, unit)


def test_a_node_without_visitor_is_not_supported(unit):
    with pytest.raises(TranslationError, match="not supported in a kernel: Lambda"):
        unit.value(ast.parse("lambda: 0", mode="eval").body)
