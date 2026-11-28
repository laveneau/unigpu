"""Translation of the operations: unary, binary, comparisons, logic and conditionals."""

from __future__ import annotations

import ast
from typing import List

from .context import FunctionContext
from .operators import Operators
from .translators import Expressions, NodeVisitor
from .values import Expr, Value

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
           ast.Mod: "%", ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
           ast.LShift: "<<", ast.RShift: ">>"}
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
            ast.NotEq: "!="}


def binary_operator(op: ast.operator) -> str:
    """Symbol of a Python binary operator (``+``, ``//``...)."""
    return _BINARY[type(op)]


class OperatorVisitor(NodeVisitor):
    """Operations, lowered by the :class:`Operators`.

    :param operators: lowers the operators of the expressions.
    """

    node_types = (ast.UnaryOp, ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp)

    def __init__(self, ctx: FunctionContext, operators: Operators):
        self.ctx = ctx
        self.operators = operators

    def visit_UnaryOp(self, node: ast.UnaryOp, expressions: Expressions) -> Value:
        operand = expressions.scalar(node.operand)
        if isinstance(node.op, ast.Not):
            return self.operators.logical_not(operand)
        if isinstance(node.op, ast.USub):
            return self.operators.negate(operand)
        if isinstance(node.op, ast.Invert):
            return self.operators.invert(operand)
        return operand  # ast.UAdd

    def visit_BinOp(self, node: ast.BinOp, expressions: Expressions) -> Value:
        if type(node.op) not in _BINARY:
            raise self.ctx.error("unsupported operator (@: matrix product)", node)
        return self.operators.binary(binary_operator(node.op), expressions.scalar(node.left),
                                     expressions.scalar(node.right))

    def visit_Compare(self, node: ast.Compare, expressions: Expressions) -> Value:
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
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        return self.operators.conjunction([expressions.scalar(v) for v in node.values], joiner)

    def visit_IfExp(self, node: ast.IfExp, expressions: Expressions) -> Value:
        return self.operators.conditional(expressions.scalar(node.test, "a condition"),
                                          expressions.scalar(node.body),
                                          expressions.scalar(node.orelse))
