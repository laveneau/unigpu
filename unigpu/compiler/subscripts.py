"""Translation of the subscripts and of the tuples."""

from __future__ import annotations

import ast

from .context import FunctionContext
from .translators import Expressions, NodeVisitor
from .values import ArrayValue, ScalarTuple, TupleValue, Value


class SubscriptVisitor(NodeVisitor):
    """Elements of arrays, items and literals of tuples.

    :param ctx: context of the function.
    """

    node_types = (ast.Subscript, ast.Tuple)

    def __init__(self, ctx: FunctionContext):
        """Keep the context."""
        self.ctx = ctx

    def visit_Subscript(self, node: ast.Subscript, expressions: Expressions) -> Value:
        """Translate an element of an array or an item of a tuple.

        :param node: the access.
        :param expressions: translates what is indexed, and the indices.
        :return: the element or the item.
        :raises TranslationError: for any other value.
        """
        base = expressions.value(node.value)
        if isinstance(base, TupleValue):
            return self._item(base, node, expressions)
        if not isinstance(base, ArrayValue):
            raise self.ctx.error("only arrays and tuples can be indexed", node)
        return expressions.element(base, node.slice, node)

    def _item(self, base: TupleValue, node: ast.Subscript, expressions: Expressions) -> Value:
        """Find an item of a tuple.

        :param base: the tuple.
        :param node: the access.
        :param expressions: gives the position, which must be a constant.
        :return: the item.
        :raises TranslationError: if the position is not a constant, or is out of range.
        """
        position = expressions.const_int(node.slice, "a constant tuple index")
        if not -len(base.items) <= position < len(base.items):
            raise self.ctx.error("tuple index out of range", node)
        return base.items[position]

    def visit_Tuple(self, node: ast.Tuple, expressions: Expressions) -> Value:
        """Translate a tuple, whose items must be scalars.

        :param node: the tuple.
        :param expressions: translates its items.
        :return: the tuple of their values.
        """
        return ScalarTuple(tuple(expressions.scalar(e) for e in node.elts))
