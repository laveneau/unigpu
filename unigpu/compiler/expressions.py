"""Translation of Python expressions into C expressions."""

from __future__ import annotations

import ast
from typing import Any, List, Optional, Sequence

from ..errors import TranslationError
from . import types as T
from .context import FunctionContext
from .text import parenthesize, strip_parens
from .translators import Expressions, ExpressionVisitor
from .values import ArrayValue, CExpression, Expr, StaticValue, Value


class ExpressionTranslator(Expressions):
    """Expressions, each kind of node translated by its :class:`ExpressionVisitor`.

    :param ctx: context of the function.
    :param visitors: the translators of the kinds of nodes.
    """

    def __init__(self, ctx: FunctionContext, visitors: Sequence[ExpressionVisitor]):
        """Associate each kind of node with its visitor."""
        self.ctx = ctx
        self.visitors = tuple(visitors)
        self._by_type = {kind: visitor for visitor in self.visitors for kind in visitor.node_types}

    def value(self, node: ast.expr) -> Value:
        """Delegate to the visitor of the kind of node."""
        visitor = self._by_type.get(type(node))
        if visitor is None:
            raise self.ctx.error("Python expression not supported in a kernel: "
                                 f"{type(node).__name__}", node)
        return visitor.visit(node, self)

    def scalar(self, node: ast.expr, what: str = "a scalar value") -> Expr:
        """Refuse the other values, calls without value included."""
        value = self.value(node)
        if not isinstance(value, Expr):
            raise self.ctx.error(f"{what} is expected here", node)
        return value

    def integer(self, node: ast.expr, what: str = "an integer") -> Expr:
        """Look at the type of the scalar."""
        value = self.scalar(node)
        if value.ty.is_float:
            raise self.ctx.error(f"{what} is expected here (type found: {value.ty})", node)
        return value

    def const_int(self, node: ast.expr, what: str) -> int:
        """Look at the Python value of the expression, which cannot be a boolean."""
        value = self.value(node)
        if isinstance(value, Expr) and isinstance(value.const, int) \
                and not isinstance(value.const, bool):
            return value.const
        raise self.ctx.error(f"{what} is expected here (a constant known at compile time: "
                             "a literal or a global variable of the module)", node)

    def dtype(self, node: ast.expr) -> T.ScalarType:
        """Convert the Python object that the expression designates."""
        value = self.value(node)
        ty = (self._scalar_type(value.obj)
              if isinstance(value, StaticValue) and value.obj is not None else None)
        if ty is None:
            raise self.ctx.error("unknown element type (use for instance gpu.float32)", node)
        return ty

    def _scalar_type(self, obj: Any) -> Optional[T.ScalarType]:
        """Find the scalar type that an object designates (a Python type, a NumPy type...).

        :param obj: object known at compile time.
        :return: the scalar type, ``None`` if there is none.
        """
        for python_type, scalar in ((bool, T.BOOL), (int, T.INT64),
                                    (float, self.ctx.default_float)):
            if obj is python_type:
                return scalar
        try:
            return T.scalar_from_dtype(obj)
        except (TypeError, TranslationError):
            return None

    def element(self, array: ArrayValue, index: ast.expr, node: ast.AST) -> Expr:
        """Check the indices, then compute the position of the element."""
        indices = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        self._check_indices(array, indices, node)
        codes = [self.integer(i, "an integer index").code for i in indices]
        return CExpression(f"{array.ptr}[{_linear_offset(array, codes)}]", array.dtype,
                           lvalue=not array.aty.read_only)

    def _check_indices(self, array: ArrayValue, indices: List[ast.expr], node: ast.AST) -> None:
        """Check the indices of an element.

        :param array: the array.
        :param indices: its indices.
        :param node: the whole access, for the messages.
        :raises TranslationError: for a slice, or a number of indices other than ``ndim``.
        """
        if any(isinstance(i, ast.Slice) for i in indices):
            raise self.ctx.error("slices (a[i:j]) are not supported in a kernel", node)
        if len(indices) != array.ndim:
            raise self.ctx.error(f"this array has {array.ndim} dimension(s): it needs "
                                 f"{array.ndim} index(es), {len(indices)} given", node)


def _linear_offset(array: ArrayValue, codes: Sequence[str]) -> str:
    """Compute the offset of an element (C order).

    :param array: the array.
    :param codes: C code of each index.
    :return: C code of the offset.
    """
    offset = strip_parens(codes[0])
    for extent, code in zip(array.shape[1:], codes[1:]):
        offset = f"{parenthesize(offset)} * {extent.code} + {parenthesize(code)}"
    return offset
