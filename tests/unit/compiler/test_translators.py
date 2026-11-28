"""Interfaces of the translators and their assembly for a pass (unit: collaborators mocked)."""

from unigpu.compiler.calls import CallVisitor
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.operations import OperatorVisitor
from unigpu.compiler.operators import OperatorLowering
from unigpu.compiler.references import ReferenceVisitor
from unigpu.compiler.statements import StatementTranslator
from unigpu.compiler.passes import translators_of
from unigpu.compiler.subscripts import SubscriptVisitor
from unigpu.compiler.translators import Expressions, Statements

from ..mocks import mock_of


def test_the_translators_realize_their_interfaces():
    assert issubclass(ExpressionTranslator, Expressions)
    assert issubclass(StatementTranslator, Statements)


def test_a_pass_has_its_translators_of_statements_expressions_and_operators():
    ctx = mock_of(FunctionContext, dialect=OpenCLDialect())
    statements = translators_of(ctx)
    assert isinstance(statements, StatementTranslator) and statements.ctx is ctx
    assert isinstance(statements.expressions, ExpressionTranslator)
    assert isinstance(statements.operators, OperatorLowering)
    visitors = {type(visitor): visitor for visitor in statements.expressions.visitors}
    assert set(visitors) == {ReferenceVisitor, SubscriptVisitor, OperatorVisitor, CallVisitor}
    assert visitors[OperatorVisitor].operators is statements.operators
    assert all(visitor.ctx is ctx for visitor in visitors.values())
    assert statements.expressions.ctx is ctx and statements.operators.ctx is ctx
