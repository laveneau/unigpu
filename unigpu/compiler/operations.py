"""Translation of the operations: unary, binary, comparisons, logic and conditionals."""

from __future__ import annotations

import ast
from typing import List, Union

from .context import FunctionContext
from .operators import Operators
from .translators import Expressions, NodeVisitor
from .values import Expr, Value

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
           ast.Mod: "%", ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
           ast.LShift: "<<", ast.RShift: ">>"}
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
            ast.NotEq: "!="}


def binary_operator(node: Union[ast.BinOp, ast.AugAssign], ctx: FunctionContext) -> str:
    """Find the symbol of the operator of ``a op b`` or of ``x op= v`` (``+``, ``//``...).

    :param node: the operation or the augmented assignment.
    :param ctx: context of the function.
    :return: the symbol of the operator in Python.
    :raises TranslationError: for a matrix product (``@``).
    """
    if type(node.op) not in _BINARY:
        raise ctx.error("unsupported operator (@: matrix product)", node)
    return _BINARY[type(node.op)]


class OperatorVisitor(NodeVisitor):
    """Operations, lowered by the :class:`Operators`.

    :param ctx: context of the function.
    :param operators: lowers the operators of the expressions.
    """

    node_types = (ast.UnaryOp, ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp)

    def __init__(self, ctx: FunctionContext, operators: Operators):
        """Keep the collaborators."""
        self.ctx = ctx
        self.operators = operators

    def visit_UnaryOp(self, node: ast.UnaryOp, expressions: Expressions) -> Value:
        """Translate ``not v``, ``-v``, ``~v`` and ``+v`` (which is ``v``).

        :param node: the operation.
        :param expressions: translates the operand.
        :return: the result.
        """
        operand = expressions.scalar(node.operand)
        if isinstance(node.op, ast.Not):
            return self.operators.logical_not(operand)
        if isinstance(node.op, ast.USub):
            return self.operators.negate(operand)
        if isinstance(node.op, ast.Invert):
            return self.operators.invert(operand)
        return operand  # ast.UAdd

    def visit_BinOp(self, node: ast.BinOp, expressions: Expressions) -> Value:
        """Translate a binary operation.

        :param node: the operation.
        :param expressions: translates the operands.
        :return: the result.
        :raises TranslationError: for a matrix product (``@``).
        """
        op = binary_operator(node, self.ctx)
        return self.operators.binary(op, expressions.scalar(node.left),
                                     expressions.scalar(node.right))

    def visit_Compare(self, node: ast.Compare, expressions: Expressions) -> Value:
        """Translate comparisons, which can be chained: ``a < b < c`` becomes ``a < b && b < c``.

        :param node: the comparisons.
        :param expressions: translates the operands.
        :return: the boolean result.
        :raises TranslationError: for another comparison (``is``, ``in``...).
        """
        parts: List[Expr] = []
        left = expressions.scalar(node.left)
        for op, right_node in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE:
                raise self.ctx.error("unsupported comparison (is, in...)", node)
            right = expressions.scalar(right_node)
            parts.append(self.operators.compare(_COMPARE[type(op)], left, right))
            left = right
        return self.operators.conjunction(parts)

    def visit_BoolOp(self, node: ast.BoolOp, expressions: Expressions) -> Value:
        """Translate ``and`` and ``or``: their result is a boolean, and not one of the operands.

        :param node: the operation.
        :param expressions: translates the operands.
        :return: the boolean result.
        """
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        return self.operators.conjunction([expressions.scalar(v) for v in node.values], joiner)

    def visit_IfExp(self, node: ast.IfExp, expressions: Expressions) -> Value:
        """Translate ``a if condition else b``.

        :param node: the conditional expression.
        :param expressions: translates the condition and both values.
        :return: the result.
        """
        return self.operators.conditional(expressions.scalar(node.test, "a condition"),
                                          expressions.scalar(node.body),
                                          expressions.scalar(node.orelse))
