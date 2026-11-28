"""Simple statements: ``pass``, ``break``, ``continue``, expressions and ``return``."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .text import strip_parens
from .translators import StatementNodeVisitor, Statements
from .values import Expr, VoidValue


class SimpleStatementVisitor(StatementNodeVisitor):
    """Statements without a body."""

    node_types = (ast.Pass, ast.Break, ast.Continue, ast.Expr, ast.Return)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_Pass(self, node: ast.Pass, statements: Statements) -> None:
        """``pass``: nothing to generate."""

    def visit_Break(self, node: ast.Break, statements: Statements) -> None:
        self.ctx.writer.line("break;")

    def visit_Continue(self, node: ast.Continue, statements: Statements) -> None:
        self.ctx.writer.line("continue;")

    def visit_Expr(self, node: ast.Expr, statements: Statements) -> None:
        if isinstance(node.value, ast.Constant):  # docstring
            return
        value = statements.expressions.value(node.value)
        if isinstance(value, (Expr, VoidValue)):
            self.ctx.writer.line(f"{strip_parens(value.code)};")

    def visit_Return(self, node: ast.Return, statements: Statements) -> None:
        if node.value is None or self.ctx.is_kernel:
            self._check_without_value(node)
            self.ctx.writer.line("return;")
            return
        value = statements.expressions.scalar(node.value, "a scalar return value")
        ty = self.ctx.merge_return(value)
        self.ctx.writer.line(f"return {strip_parens(self.ctx.coerce(value, ty))};")

    def _check_without_value(self, node: ast.Return) -> None:
        """:raises TranslationError: if a kernel returns a value, or if a function
        returning a value returns none."""
        if self.ctx.is_kernel and node.value is not None:
            raise self.ctx.error("a kernel does not return a value: write the result "
                                 "into an array", node)
        if not self.ctx.is_kernel and self.ctx.return_type is not None:
            raise self.ctx.error("return without a value in a function that returns a "
                                 "value", node)
