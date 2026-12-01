"""Simple statements: ``pass``, ``break``, ``continue``, expressions and ``return``."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .text import strip_parens
from .translators import StatementNodeVisitor, Statements
from .values import Expr, VoidValue


class SimpleStatementVisitor(StatementNodeVisitor):
    """Statements without a body.

    :param ctx: context of the function.
    """

    node_types = (ast.Pass, ast.Break, ast.Continue, ast.Expr, ast.Return)

    def __init__(self, ctx: FunctionContext):
        """Keep the context."""
        self.ctx = ctx

    def visit_Pass(self, node: ast.Pass, statements: Statements) -> None:
        """Generate nothing for ``pass``.

        :param node: the statement.
        :param statements: not used.
        """

    def visit_Break(self, node: ast.Break, statements: Statements) -> None:
        """Write ``break``, which is the same in C.

        :param node: the statement.
        :param statements: not used.
        """
        self.ctx.writer.line("break;")

    def visit_Continue(self, node: ast.Continue, statements: Statements) -> None:
        """Write ``continue``, which is the same in C.

        :param node: the statement.
        :param statements: not used.
        """
        self.ctx.writer.line("continue;")

    def visit_Expr(self, node: ast.Expr, statements: Statements) -> None:
        """Write an expression alone, such as a call; a constant, such as the docstring, is skipped.

        :param node: the statement.
        :param statements: gives the translator of the expression.
        """
        if isinstance(node.value, ast.Constant):  # docstring
            return
        value = statements.expressions.value(node.value)
        if isinstance(value, (Expr, VoidValue)):
            self.ctx.writer.line(f"{strip_parens(value.code)};")

    def visit_Return(self, node: ast.Return, statements: Statements) -> None:
        """Translate ``return``, whose value widens the return type of a device function.

        :param node: the statement.
        :param statements: gives the translator of the value.
        :raises TranslationError: if the value is missing, not allowed or not a scalar.
        """
        if node.value is None or self.ctx.is_kernel:
            self._check_without_value(node)
            self.ctx.writer.line("return;")
            return
        value = statements.expressions.scalar(node.value, "a scalar return value")
        ty = self.ctx.merge_return(value)
        self.ctx.writer.line(f"return {strip_parens(self.ctx.coerce(value, ty))};")

    def _check_without_value(self, node: ast.Return) -> None:
        """Check a ``return`` in a kernel, or without a value.

        :param node: the statement.
        :raises TranslationError: if a kernel returns a value, or if a function returning a value
            returns none.
        """
        if self.ctx.is_kernel and node.value is not None:
            raise self.ctx.error("a kernel does not return a value: write the result "
                                 "into an array", node)
        if not self.ctx.is_kernel and self.ctx.return_type is not None:
            raise self.ctx.error("return without a value in a function that returns a "
                                 "value", node)
