"""Interfaces of the translators and their assembly for a pass (unit: every translator that
the pass assembles is mocked)."""

from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from unigpu.compiler import passes
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.passes import translators_of
from unigpu.compiler.statements import StatementTranslator
from unigpu.compiler.translators import Expressions, Statements

from ..mocks import mock_of

TRANSLATORS = ("BinaryLowering", "OperatorLowering", "ReferenceVisitor", "SubscriptVisitor",
               "OperatorVisitor", "CallVisitor", "ExpressionTranslator", "TargetStore",
               "SimpleStatementVisitor", "ConditionVisitor", "RangeLoopVisitor",
               "AssignmentVisitor", "StatementTranslator")


@pytest.fixture
def made(monkeypatch):
    """The translators that a pass assembles, replaced by mocks."""
    mocks = {name: create_autospec(getattr(passes, name)) for name in TRANSLATORS}
    for name, mock in mocks.items():
        monkeypatch.setattr(passes, name, mock)
    return SimpleNamespace(**mocks)


@pytest.fixture
def ctx():
    return mock_of(FunctionContext)


def test_the_translators_realize_their_interfaces():
    assert issubclass(ExpressionTranslator, Expressions)
    assert issubclass(StatementTranslator, Statements)


def test_a_pass_has_its_translators_of_statements_expressions_and_operators(made, ctx):
    assert translators_of(ctx) is made.StatementTranslator.return_value
    made.BinaryLowering.assert_called_once_with(ctx)
    made.OperatorLowering.assert_called_once_with(ctx, made.BinaryLowering.return_value)
    made.OperatorVisitor.assert_called_once_with(ctx, made.OperatorLowering.return_value)
    for visitor in (made.ReferenceVisitor, made.SubscriptVisitor, made.CallVisitor):
        visitor.assert_called_once_with(ctx)
    made.ExpressionTranslator.assert_called_once_with(ctx, (
        made.ReferenceVisitor.return_value, made.SubscriptVisitor.return_value,
        made.OperatorVisitor.return_value, made.CallVisitor.return_value))


def test_a_pass_translates_each_kind_of_statement_with_its_visitor(made, ctx):
    translators_of(ctx)
    expressions = made.ExpressionTranslator.return_value
    made.TargetStore.assert_called_once_with(ctx, expressions)
    for visitor in (made.SimpleStatementVisitor, made.ConditionVisitor, made.RangeLoopVisitor):
        visitor.assert_called_once_with(ctx)
    made.AssignmentVisitor.assert_called_once_with(ctx, made.TargetStore.return_value,
                                                   made.OperatorLowering.return_value)
    made.StatementTranslator.assert_called_once_with(ctx, expressions, (
        made.SimpleStatementVisitor.return_value, made.ConditionVisitor.return_value,
        made.RangeLoopVisitor.return_value, made.AssignmentVisitor.return_value))
