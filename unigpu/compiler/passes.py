"""Assembly of the translators of a pass (part of the composition root, :func:`translate`)."""

from __future__ import annotations

from .arithmetic import BinaryLowering
from .calls import CallVisitor
from .context import FunctionContext
from .expressions import ExpressionTranslator
from .operations import OperatorVisitor
from .operators import OperatorLowering
from .references import ReferenceVisitor
from .statements import StatementTranslator
from .subscripts import SubscriptVisitor
from .translators import Statements


def translators_of(ctx: FunctionContext) -> Statements:
    """Translators of statements, expressions and operators, sharing ``ctx``."""
    operators = OperatorLowering(ctx, BinaryLowering(ctx))
    visitors = (ReferenceVisitor(ctx), SubscriptVisitor(ctx), OperatorVisitor(ctx, operators),
                CallVisitor(ctx))
    return StatementTranslator(ctx, ExpressionTranslator(ctx, visitors), operators)
