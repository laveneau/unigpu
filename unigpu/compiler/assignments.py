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

    :param ctx: context of the function.
    :param targets: assigns the values to the targets.
    :param operators: lowers the operator of the augmented assignments.
    """

    node_types = (ast.Assign, ast.AnnAssign, ast.AugAssign)

    def __init__(self, ctx: FunctionContext, targets: Targets, operators: Operators):
        """Keep the collaborators."""
        self.ctx = ctx
        self.targets = targets
        self.operators = operators

    def visit_Assign(self, node: ast.Assign, statements: Statements) -> None:
        """Translate ``x = v`` or ``x = y = v``; the name of the first target is a hint to name what
        the value creates.

        :param node: the assignment.
        :param statements: gives the translator of the value.
        """
        first = node.targets[0]
        self.ctx.state.binding_hint = first.id if isinstance(first, ast.Name) else None
        try:
            value = statements.expressions.value(node.value)
        finally:
            self.ctx.state.binding_hint = None
        for target in node.targets:
            self.targets.assign(target, value, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign, statements: Statements) -> None:
        """Translate ``x: t = v``, which fixes the type of the variable; the value is optional.

        :param node: the assignment.
        :param statements: gives the translator of the type and of the value.
        :raises TranslationError: if the target is not a name.
        """
        if not isinstance(node.target, ast.Name):
            raise self.ctx.error("type annotation on an unsupported target", node)
        ty = statements.expressions.dtype(node.annotation)
        if self.ctx.scope.annotate(node.target.id, ty):
            self.ctx.mark_changed()
        if node.value is not None:
            value = statements.expressions.value(node.value)
            self.targets.assign(node.target, value, node.value)

    def visit_AugAssign(self, node: ast.AugAssign, statements: Statements) -> None:
        """Translate ``x op= v``, in the compact form when it is equivalent in C.

        :param node: the assignment.
        :param statements: gives the translator of the target and of the value.
        :raises TranslationError: for an unsupported target, or a matrix product (``@=``).
        """
        target = self._augmented_target(node)
        op = binary_operator(node, self.ctx)
        current = statements.expressions.scalar(_loaded(target))
        operand = statements.expressions.scalar(node.value)
        result = self.operators.binary(op, current, operand)
        if _compact(op, (current, operand), result):
            self._store_compact(target, op, (current, operand, result))
        else:
            self.targets.store(target, result)

    def _store_compact(self, target: ast.expr, op: str,
                       values: Tuple[Expr, Expr, Expr]) -> None:
        """Write ``x op= v`` in C.

        :param target: the target.
        :param op: symbol of the operator.
        :param values: current value, operand and result of ``x op v``.
        """
        current, operand, result = values
        if isinstance(target, ast.Name):
            self.ctx.assign(target.id, result.ty, result.weak)
        self.targets.store(target, CExpression(self.ctx.coerce(operand, current.ty), current.ty),
                           op)

    def _augmented_target(self, node: ast.AugAssign) -> ast.expr:
        """Check the target of an augmented assignment.

        :param node: the assignment.
        :return: its target.
        :raises TranslationError: if the target is neither a name nor an element.
        """
        if not isinstance(node.target, (ast.Name, ast.Subscript)):
            raise self.ctx.error("unsupported target for an augmented assignment", node)
        return node.target


def _loaded(target: ast.expr) -> ast.expr:
    """Make the expression that reads a target (the current value of ``x`` in ``x op= v``).

    :param target: name or element.
    :return: expression at the same position.
    """
    if isinstance(target, ast.Name):
        return ast.copy_location(ast.Name(target.id, ast.Load()), target)
    return target


def _compact(op: str, operands: Tuple[Expr, Expr], result: Expr) -> bool:
    """Tell whether ``x op= v`` is equivalent in C to ``x = x op v``, without conversion.

    :param op: symbol of the operator.
    :param operands: current value and operand.
    :param result: result of ``x op v``.
    :return: true if the compact form can be used.
    """
    current, operand = operands
    return (op in _COMPACT_OPERATORS and result.ty == current.ty
            and (operand.ty == current.ty or operand.is_const)
            and (op != "/" or current.ty.is_float))
