"""Translation of Python statements into C statements."""

from __future__ import annotations

import ast
from typing import Sequence

from ..errors import TranslationError
from .context import FunctionContext
from .translators import Expressions, Statements, StatementVisitor


class StatementTranslator(Statements):
    """Statements, each kind translated by its :class:`StatementVisitor`; the C code
    goes to ``ctx.writer``.

    :param expressions: translates the expressions of the statements.
    :param visitors: the translators of the kinds of statements.
    """

    def __init__(self, ctx: FunctionContext, expressions: Expressions,
                 visitors: Sequence[StatementVisitor]):
        self.ctx = ctx
        self.expressions = expressions
        self.visitors = tuple(visitors)
        self._by_type = {kind: visitor for visitor in self.visitors for kind in visitor.node_types}

    def body(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, node: ast.stmt) -> None:
        """Translate a statement; errors are located on its line."""
        visitor = self._by_type.get(type(node))
        if visitor is None:
            raise self.ctx.error("Python statement not supported in a kernel: "
                                 f"{type(node).__name__}", node)
        try:
            visitor.visit(node, self)
        except TranslationError as error:
            raise error.with_location(self.ctx.source.locate(node)) from None

    def loop(self, header: str, statements: Sequence[ast.stmt]) -> None:
        self.ctx.state.loop_depth += 1
        try:
            with self.ctx.writer.block(header):
                self.body(statements)
        finally:
            self.ctx.state.loop_depth -= 1
