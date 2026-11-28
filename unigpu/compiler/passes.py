"""Assembly of the translators of a pass (part of the composition root, :func:`translate`)."""

from __future__ import annotations

from typing import Tuple

from .arithmetic import BinaryLowering
from .assignments import AssignmentVisitor
from .calls import CallVisitor
from .conditions import ConditionVisitor
from .context import FunctionContext
from .expressions import ExpressionTranslator
from .loops import RangeLoopVisitor
from .operations import OperatorVisitor
from .operators import OperatorLowering, Operators
from .references import ReferenceVisitor
from .simple_statements import SimpleStatementVisitor
from .statements import StatementTranslator
from .subscripts import SubscriptVisitor
from .targets import TargetStore
from .translators import Expressions, Statements, StatementVisitor


def translators_of(ctx: FunctionContext) -> Statements:
    """Translators of statements, expressions and operators, sharing ``ctx``."""
    operators = OperatorLowering(ctx, BinaryLowering(ctx))
    expressions = _expressions(ctx, operators)
    return StatementTranslator(ctx, expressions, _statements(ctx, expressions, operators))


def _expressions(ctx: FunctionContext, operators: Operators) -> Expressions:
    visitors = (ReferenceVisitor(ctx), SubscriptVisitor(ctx), OperatorVisitor(ctx, operators),
                CallVisitor(ctx))
    return ExpressionTranslator(ctx, visitors)


def _statements(ctx: FunctionContext, expressions: Expressions,
                operators: Operators) -> Tuple[StatementVisitor, ...]:
    targets = TargetStore(ctx, expressions)
    return (SimpleStatementVisitor(ctx), ConditionVisitor(ctx), RangeLoopVisitor(ctx),
            AssignmentVisitor(ctx, targets, operators))
