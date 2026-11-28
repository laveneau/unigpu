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

    :param visitors: the translators of the kinds of nodes.
    """

    def __init__(self, ctx: FunctionContext, visitors: Sequence[ExpressionVisitor]):
        self.ctx = ctx
        self.visitors = tuple(visitors)
        self._by_type = {kind: visitor for visitor in self.visitors for kind in visitor.node_types}

    def value(self, node: ast.expr) -> Value:
        visitor = self._by_type.get(type(node))
        if visitor is None:
            raise self.ctx.error("Python expression not supported in a kernel: "
                                 f"{type(node).__name__}", node)
        return visitor.visit(node, self)

    def scalar(self, node: ast.expr, what: str = "a scalar value") -> Expr:
        value = self.value(node)
        if not isinstance(value, Expr) or value.is_void:
            raise self.ctx.error(f"{what} is expected here", node)
        return value

    def integer(self, node: ast.expr, what: str = "an integer") -> Expr:
        value = self.scalar(node)
        if value.ty.is_float:
            raise self.ctx.error(f"{what} is expected here (type found: {value.ty})", node)
        return value

    def const_int(self, node: ast.expr, what: str) -> int:
        value = self.value(node)
        if isinstance(value, Expr) and isinstance(value.const, int) \
                and not isinstance(value.const, bool):
            return value.const
        raise self.ctx.error(f"{what} is expected here (a constant known at compile time: "
                             "a literal or a global variable of the module)", node)

    def dtype(self, node: ast.expr) -> T.ScalarType:
        value = self.value(node)
        ty = (self._scalar_type(value.obj)
              if isinstance(value, StaticValue) and value.obj is not None else None)
        if ty is None:
            raise self.ctx.error("unknown element type (use for instance gpu.float32)", node)
        return ty

    def _scalar_type(self, obj: Any) -> Optional[T.ScalarType]:
        """Scalar type that ``obj`` designates (a Python type, a NumPy type...), if any."""
        for python_type, scalar in ((bool, T.BOOL), (int, T.INT64),
                                    (float, self.ctx.default_float)):
            if obj is python_type:
                return scalar
        try:
            return T.scalar_from_dtype(obj)
        except (TypeError, TranslationError):
            return None

    def element(self, array: ArrayValue, index: ast.expr, node: ast.AST) -> Expr:
        indices = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        self._check_indices(array, indices, node)
        codes = [self.integer(i, "an integer index").code for i in indices]
        return CExpression(f"{array.ptr}[{_linear_offset(array, codes)}]", array.dtype,
                           lvalue=not array.aty.read_only)

    def _check_indices(self, array: ArrayValue, indices: List[ast.expr], node: ast.AST) -> None:
        """:raises TranslationError: for a slice, or a number of indices other than ``ndim``."""
        if any(isinstance(i, ast.Slice) for i in indices):
            raise self.ctx.error("slices (a[i:j]) are not supported in a kernel", node)
        if len(indices) != array.ndim:
            raise self.ctx.error(f"this array has {array.ndim} dimension(s): it needs "
                                 f"{array.ndim} index(es), {len(indices)} given", node)


def _linear_offset(array: ArrayValue, codes: Sequence[str]) -> str:
    """Offset of an element of ``array`` (C order), from the codes of its indices."""
    offset = strip_parens(codes[0])
    for extent, code in zip(array.shape[1:], codes[1:]):
        offset = f"{parenthesize(offset)} * {extent.code} + {parenthesize(code)}"
    return offset
