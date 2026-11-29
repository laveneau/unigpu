"""Translation of the references: constants, names and attributes."""

from __future__ import annotations

import ast
from typing import Any

import numpy as np

from . import types as T
from .context import FunctionContext
from .naming import c_identifier
from .scope import Variable
from .translators import Expressions, NodeVisitor
from .values import (ArrayValue, CExpression, CompileTimeObject, Expr, ScalarTuple, StaticValue,
                     Value)

_ARRAY_ATTRIBUTES = ("shape", "size", "ndim")


class ReferenceVisitor(NodeVisitor):
    """Constants, names and attributes: variables, arrays and objects known at compile time."""

    node_types = (ast.Constant, ast.Name, ast.Attribute)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_Constant(self, node: ast.Constant, expressions: Expressions) -> Value:
        if isinstance(node.value, str):
            return CompileTimeObject(node.value)
        if node.value is None or isinstance(node.value, (complex, bytes)):
            raise self.ctx.error(f"constant not supported in a kernel: {node.value!r}", node)
        return self.classify(node.value)

    def visit_Name(self, node: ast.Name, expressions: Expressions) -> Value:
        name, scope = node.id, self.ctx.scope
        array = scope.array(name)
        if array is not None:
            return array
        variable = scope.variable(name)
        if variable is not None:
            return self._variable(variable, node)
        if name in self.ctx.source.assigned_names:
            return self._untyped(name)
        return self._global(node)

    def _variable(self, variable: Variable, node: ast.Name) -> Expr:
        self.ctx.check_defined(node.id, node)
        return CExpression(c_identifier(node.id), variable.ty,
                           variable.weak and not variable.fixed, lvalue=True)

    def _untyped(self, name: str) -> Expr:
        """Local variable not typed yet: it will be at the next pass."""
        self.ctx.note_untyped_read()
        return CExpression(c_identifier(name), T.INT32, weak=True)

    def _global(self, node: ast.Name) -> Value:
        obj = self.ctx.source.lookup(node.id)
        if self.ctx.source.is_missing(obj):
            raise self.ctx.error(f"unknown name: '{node.id}'", node)
        return self._referenced(obj, node)

    def visit_Attribute(self, node: ast.Attribute, expressions: Expressions) -> Value:
        base = expressions.value(node.value)
        if isinstance(base, ArrayValue):
            return self._array_attribute(base, node)
        if not isinstance(base, StaticValue):
            raise self.ctx.error(f"unsupported attribute: .{node.attr}", node)
        handler = self.ctx.registry.attribute(base.obj)
        if handler is not None:
            return handler.lower_attribute(base.obj, self.ctx, node)
        return self._attribute_of(base.obj, node)

    def _attribute_of(self, obj: Any, node: ast.Attribute) -> Value:
        try:
            value = getattr(obj, node.attr)
        except AttributeError:
            raise self.ctx.error(f"unknown attribute: {node.attr}", node) from None
        return self._referenced(value, node)

    def _referenced(self, obj: Any, node: ast.expr) -> Value:
        """Value of ``obj``, named by ``node``: a primitive, or known at compile time."""
        handler = self.ctx.registry.value(obj)
        return self.classify(obj) if handler is None else handler.lower_value(self.ctx, node)

    def _array_attribute(self, array: ArrayValue, node: ast.Attribute) -> Value:
        if node.attr == "shape":
            return ScalarTuple(array.shape)
        if node.attr == "ndim":
            return CExpression(str(array.ndim), T.INT32, const=array.ndim)
        if node.attr == "size":
            return _array_size(array)
        raise self.ctx.error(f"unsupported array attribute: .{node.attr} (available: "
                             f"{', '.join(_ARRAY_ATTRIBUTES)})", node)

    def classify(self, obj: Any) -> Value:
        """Value of a Python object known at compile time (constant, module, function...)."""
        if isinstance(obj, (bool, np.bool_)):
            return self._literal(bool(obj), T.BOOL, weak=True)
        if isinstance(obj, int):
            in_range = T.INT32_MIN <= obj <= T.INT32_MAX
            return self._literal(obj, T.INT32 if in_range else T.INT64, weak=True)
        if isinstance(obj, float):
            return self._literal(obj, self.ctx.default_float, weak=True)
        if isinstance(obj, np.generic):
            return self._literal(obj.item(), T.scalar_from_dtype(obj.dtype), weak=False)
        return CompileTimeObject(obj)

    def _literal(self, value: Any, ty: T.ScalarType, weak: bool) -> Expr:
        return CExpression(self.ctx.dialect.literal(value, ty), ty, weak, const=value)


def _array_size(array: ArrayValue) -> Expr:
    """Number of elements of ``array``: a constant if its dimensions are."""
    if all(extent.is_const for extent in array.shape):
        size = int(np.prod([extent.const for extent in array.shape]))
        return CExpression(str(size), T.INT32, const=size)
    if array.ndim == 1:
        return array.shape[0]
    return CExpression("(" + " * ".join(e.code for e in array.shape) + ")", T.INT32)
