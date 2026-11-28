"""Contract of the visitors of statements and of expressions: what the translators of a
function may expect of every visitor they are given (Liskov substitution), checked on each
realization. A visitor names the kinds of nodes it translates, and gives each node of these
kinds to its method ``visit_<kind>``; the context, the targets, the operators and the
translators of the sub-nodes are mocked."""

import ast

import pytest

from unigpu.compiler.assignments import AssignmentVisitor
from unigpu.compiler.calls import CallVisitor
from unigpu.compiler.conditions import ConditionVisitor
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.loops import RangeLoopVisitor
from unigpu.compiler.operations import OperatorVisitor
from unigpu.compiler.operators import Operators
from unigpu.compiler.references import ReferenceVisitor
from unigpu.compiler.simple_statements import SimpleStatementVisitor
from unigpu.compiler.subscripts import SubscriptVisitor
from unigpu.compiler.targets import Targets
from unigpu.compiler.translators import (ExpressionVisitor, Expressions, Statements,
                                         StatementVisitor)

from unit.mocks import mock_of, realizes


def visitor(realization):
    """Visitor built on a mocked context (and mocked targets and operators)."""
    extra = {AssignmentVisitor: (mock_of(Targets), mock_of(Operators)),
             OperatorVisitor: (mock_of(Operators),)}.get(realization, ())
    return realization(mock_of(FunctionContext), *extra)


class VisitorContract:
    """What every visitor guarantees; a realization gives its interface and its nodes."""

    realization: type
    interface: type
    node_base: type
    translator: type

    def test_it_is_a_visitor(self):
        assert realizes(self.realization, self.interface)
        assert isinstance(visitor(self.realization), self.interface)

    def test_it_names_the_kinds_of_nodes_it_translates(self):
        kinds = self.realization.node_types
        assert isinstance(kinds, tuple) and kinds
        assert all(issubclass(kind, self.node_base) for kind in kinds)
        assert len(set(kinds)) == len(kinds)

    def test_each_kind_of_node_has_its_method(self):
        for kind in self.realization.node_types:
            assert callable(getattr(self.realization, f"visit_{kind.__name__}", None)), kind

    def test_a_node_is_given_to_the_method_of_its_kind(self, monkeypatch):
        unit, translator, visited = visitor(self.realization), mock_of(self.translator), []
        nodes = [kind.__new__(kind) for kind in self.realization.node_types]
        for node in nodes:
            monkeypatch.setattr(unit, f"visit_{type(node).__name__}",
                                lambda node, translator: visited.append((node, translator)))
            unit.visit(node, translator)
        assert visited == [(node, translator) for node in nodes]


class StatementVisitorContract(VisitorContract):
    interface = StatementVisitor
    node_base = ast.stmt
    translator = Statements


class ExpressionVisitorContract(VisitorContract):
    interface = ExpressionVisitor
    node_base = ast.expr
    translator = Expressions

    def test_the_value_of_a_node_is_that_of_its_method(self, monkeypatch):
        unit, expressions = visitor(self.realization), mock_of(Expressions)
        for kind in self.realization.node_types:
            node = kind.__new__(kind)
            monkeypatch.setattr(unit, f"visit_{kind.__name__}", lambda node, e, kind=kind: kind)
            assert unit.visit(node, expressions) is kind


STATEMENT_VISITORS = (SimpleStatementVisitor, ConditionVisitor, RangeLoopVisitor,
                      AssignmentVisitor)
EXPRESSION_VISITORS = (ReferenceVisitor, SubscriptVisitor, OperatorVisitor, CallVisitor)


@pytest.mark.parametrize("visitors", [STATEMENT_VISITORS, EXPRESSION_VISITORS])
def test_each_kind_of_node_has_one_visitor(visitors):
    kinds = [kind for realization in visitors for kind in realization.node_types]
    assert len(set(kinds)) == len(kinds)


class TestSimpleStatementVisitor(StatementVisitorContract):
    realization = SimpleStatementVisitor


class TestConditionVisitor(StatementVisitorContract):
    realization = ConditionVisitor


class TestRangeLoopVisitor(StatementVisitorContract):
    realization = RangeLoopVisitor


class TestAssignmentVisitor(StatementVisitorContract):
    realization = AssignmentVisitor


class TestReferenceVisitor(ExpressionVisitorContract):
    realization = ReferenceVisitor


class TestSubscriptVisitor(ExpressionVisitorContract):
    realization = SubscriptVisitor


class TestOperatorVisitor(ExpressionVisitorContract):
    realization = OperatorVisitor


class TestCallVisitor(ExpressionVisitorContract):
    realization = CallVisitor
