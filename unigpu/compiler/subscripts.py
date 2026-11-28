"""Translation of the subscripts and of the tuples."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .translators import Expressions, NodeVisitor
from .values import ArrayValue, ScalarTuple, TupleValue, Value


class SubscriptVisitor(NodeVisitor):
    """Elements of arrays, items and literals of tuples."""

    node_types = (ast.Subscript, ast.Tuple)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_Subscript(self, node: ast.Subscript, expressions: Expressions) -> Value:
        base = expressions.value(node.value)
        if isinstance(base, TupleValue):
            return self._item(base, node, expressions)
        if not isinstance(base, ArrayValue):
            raise self.ctx.error("only arrays and tuples can be indexed", node)
        return expressions.element(base, node.slice, node)

    def _item(self, base: TupleValue, node: ast.Subscript, expressions: Expressions) -> Value:
        """Item of a tuple, at a constant position."""
        position = expressions.const_int(node.slice, "a constant tuple index")
        if not -len(base.items) <= position < len(base.items):
            raise self.ctx.error("tuple index out of range", node)
        return base.items[position]

    def visit_Tuple(self, node: ast.Tuple, expressions: Expressions) -> Value:
        return ScalarTuple(tuple(expressions.scalar(e) for e in node.elts))
