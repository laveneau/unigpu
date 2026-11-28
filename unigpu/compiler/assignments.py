"""Assignments: simple, annotated and augmented."""

from __future__ import annotations

import ast
from typing import Tuple

from .context import FunctionContext
from .operations import binary_operator
from .operators import Operators
from .targets import Targets
from .translators import StatementNodeVisitor, Statements
from .values import CExpression, Expr

_COMPACT_OPERATORS = ("+", "-", "*", "/")


class AssignmentVisitor(StatementNodeVisitor):
    """``x = v``, ``x: t = v`` and ``x op= v``.

    :param targets: assigns the values to the targets.
    :param operators: lowers the operator of the augmented assignments.
    """

    node_types = (ast.Assign, ast.AnnAssign, ast.AugAssign)

    def __init__(self, ctx: FunctionContext, targets: Targets, operators: Operators):
        self.ctx = ctx
        self.targets = targets
        self.operators = operators

    def visit_Assign(self, node: ast.Assign, statements: Statements) -> None:
        first = node.targets[0]
        self.ctx.state.binding_hint = first.id if isinstance(first, ast.Name) else None
        try:
            value = statements.expressions.value(node.value)
        finally:
            self.ctx.state.binding_hint = None
        for target in node.targets:
            self.targets.assign(target, value, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign, statements: Statements) -> None:
        if not isinstance(node.target, ast.Name):
            raise self.ctx.error("type annotation on an unsupported target", node)
        ty = statements.expressions.dtype(node.annotation)
        if self.ctx.scope.annotate(node.target.id, ty):
            self.ctx.mark_changed()
        if node.value is not None:
            value = statements.expressions.value(node.value)
            self.targets.assign(node.target, value, node.value)

    def visit_AugAssign(self, node: ast.AugAssign, statements: Statements) -> None:
        target = self._augmented_target(node)
        current = statements.expressions.scalar(_loaded(target))
        operand = statements.expressions.scalar(node.value)
        op = binary_operator(node.op)
        result = self.operators.binary(op, current, operand)
        if _compact(op, (current, operand), result):
            self._store_compact(target, op, (current, operand, result))
        else:
            self.targets.store(target, result)

    def _store_compact(self, target: ast.expr, op: str,
                       values: Tuple[Expr, Expr, Expr]) -> None:
        """``x op= v`` in C, for the current value, operand and result of ``x op v``."""
        current, operand, result = values
        if isinstance(target, ast.Name) and self.ctx.scope.assign(target.id, result.ty,
                                                                  result.weak):
            self.ctx.mark_changed()
        self.targets.store(target, CExpression(self.ctx.coerce(operand, current.ty), current.ty),
                           op)

    def _augmented_target(self, node: ast.AugAssign) -> ast.expr:
        """:raises TranslationError: if the target is neither a name nor an element."""
        if not isinstance(node.target, (ast.Name, ast.Subscript)):
            raise self.ctx.error("unsupported target for an augmented assignment", node)
        return node.target


def _loaded(target: ast.expr) -> ast.expr:
    """``target`` read (the current value of ``x`` in ``x op= v``)."""
    if isinstance(target, ast.Name):
        return ast.copy_location(ast.Name(target.id, ast.Load()), target)
    return target


def _compact(op: str, operands: Tuple[Expr, Expr], result: Expr) -> bool:
    """Is ``x op= v`` equivalent to ``x = x op v`` without conversion?"""
    current, operand = operands
    return (op in _COMPACT_OPERATORS and result.ty == current.ty
            and (operand.ty == current.ty or operand.is_const)
            and (op != "/" or current.ty.is_float))
