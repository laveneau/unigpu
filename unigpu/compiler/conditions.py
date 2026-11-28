"""Statements governed by a condition: ``if``/``elif``/``else`` and ``while``."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .text import strip_parens
from .translators import StatementNodeVisitor, Statements


class ConditionVisitor(StatementNodeVisitor):
    """Conditions and conditional loops."""

    node_types = (ast.If, ast.While)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_If(self, node: ast.If, statements: Statements) -> None:
        self.ctx.writer.open(self._header("if", node.test, statements))
        self._branches(node, statements)

    def _branches(self, node: ast.If, statements: Statements) -> None:
        """Body of ``node`` and its ``elif`` and ``else`` branches, closed."""
        statements.body(node.body)
        orelse = node.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            self.ctx.writer.reopen(self._header("else if", orelse[0].test, statements))
            self._branches(orelse[0], statements)
            return
        if orelse:
            self.ctx.writer.reopen("else")
            statements.body(orelse)
        self.ctx.writer.close()

    def visit_While(self, node: ast.While, statements: Statements) -> None:
        if node.orelse:
            raise self.ctx.error("while ... else is not supported", node)
        statements.loop(self._header("while", node.test, statements), node.body)

    @staticmethod
    def _header(keyword: str, test: ast.expr, statements: Statements) -> str:
        condition = statements.expressions.scalar(test, "a condition")
        return f"{keyword} ({strip_parens(condition.code)})"
