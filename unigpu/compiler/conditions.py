"""Statements governed by a condition: ``if``/``elif``/``else`` and ``while``."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .text import strip_parens
from .translators import StatementNodeVisitor, Statements


class ConditionVisitor(StatementNodeVisitor):
    """Conditions and conditional loops.

    :param ctx: context of the function.
    """

    node_types = (ast.If, ast.While)

    def __init__(self, ctx: FunctionContext):
        """Keep the context."""
        self.ctx = ctx

    def visit_If(self, node: ast.If, statements: Statements) -> None:
        """Translate ``if``, with all its branches.

        :param node: the first condition.
        :param statements: translates the branches.
        """
        self.ctx.writer.open(self._header("if", node.test, statements))
        self._branches(node, statements)

    def _branches(self, node: ast.If, statements: Statements) -> None:
        """Translate the body of a condition, then its ``elif`` and ``else`` branches, and close the
        last block.

        :param node: condition whose block is open.
        :param statements: translates the branches.
        """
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
        """Translate ``while``.

        :param node: the loop.
        :param statements: translates its body.
        :raises TranslationError: for ``while ... else``.
        """
        if node.orelse:
            raise self.ctx.error("while ... else is not supported", node)
        statements.loop(self._header("while", node.test, statements), node.body)

    @staticmethod
    def _header(keyword: str, test: ast.expr, statements: Statements) -> str:
        """Write what precedes the brace of a block.

        :param keyword: C keyword (``if``, ``else if``, ``while``).
        :param test: Python condition.
        :param statements: gives the translator of the condition.
        :return: the keyword and the condition, in C.
        """
        condition = statements.expressions.scalar(test, "a condition")
        return f"{keyword} ({strip_parens(condition.code)})"
