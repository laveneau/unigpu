"""Assembly of the translators of a pass (part of the composition root, :func:`translate`)."""

from __future__ import annotations

from .arithmetic import BinaryLowering
from .context import FunctionContext
from .expressions import ExpressionTranslator
from .operators import OperatorLowering
from .statements import StatementTranslator
from .translators import Statements


def translators_of(ctx: FunctionContext) -> Statements:
    """Translators of statements, expressions and operators, sharing ``ctx``."""
    operators = OperatorLowering(ctx, BinaryLowering(ctx))
    return StatementTranslator(ctx, ExpressionTranslator(ctx, operators), operators)
