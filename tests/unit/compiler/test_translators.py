"""Interfaces of the translators and their assembly for a pass (unit: collaborators mocked)."""

from unigpu.compiler.assignments import AssignmentVisitor
from unigpu.compiler.calls import CallVisitor
from unigpu.compiler.conditions import ConditionVisitor
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.loops import RangeLoopVisitor
from unigpu.compiler.operations import OperatorVisitor
from unigpu.compiler.operators import OperatorLowering
from unigpu.compiler.references import ReferenceVisitor
from unigpu.compiler.simple_statements import SimpleStatementVisitor
from unigpu.compiler.statements import StatementTranslator
from unigpu.compiler.passes import translators_of
from unigpu.compiler.subscripts import SubscriptVisitor
from unigpu.compiler.targets import TargetStore
from unigpu.compiler.translators import Expressions, Statements

from ..mocks import mock_of


def test_the_translators_realize_their_interfaces():
    assert issubclass(ExpressionTranslator, Expressions)
    assert issubclass(StatementTranslator, Statements)


def test_a_pass_has_its_translators_of_statements_expressions_and_operators():
    ctx = mock_of(FunctionContext, dialect=OpenCLDialect())
    statements = translators_of(ctx)
    assert isinstance(statements, StatementTranslator) and statements.ctx is ctx
    expressions = statements.expressions
    assert isinstance(expressions, ExpressionTranslator) and expressions.ctx is ctx
    visitors = {type(visitor): visitor for visitor in expressions.visitors}
    assert set(visitors) == {ReferenceVisitor, SubscriptVisitor, OperatorVisitor, CallVisitor}
    assert all(visitor.ctx is ctx for visitor in visitors.values())
    operators = visitors[OperatorVisitor].operators
    assert isinstance(operators, OperatorLowering) and operators.ctx is ctx


def test_a_pass_translates_each_kind_of_statement_with_its_visitor():
    ctx = mock_of(FunctionContext, dialect=OpenCLDialect())
    statements = translators_of(ctx)
    visitors = {type(visitor): visitor for visitor in statements.visitors}
    assert set(visitors) == {SimpleStatementVisitor, ConditionVisitor, RangeLoopVisitor,
                             AssignmentVisitor}
    assert all(visitor.ctx is ctx for visitor in visitors.values())
    assignments = visitors[AssignmentVisitor]
    operators = {type(v): v for v in statements.expressions.visitors}[OperatorVisitor].operators
    assert assignments.operators is operators
    assert isinstance(assignments.targets, TargetStore) and assignments.targets.ctx is ctx
    assert assignments.targets.expressions is statements.expressions
