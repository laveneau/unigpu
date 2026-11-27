"""Translation of Python expressions into C expressions."""

from __future__ import annotations

import ast
from typing import Any, List, Sequence

import numpy as np

from ..errors import TranslationError
from . import types as T
from .text import parenthesize, strip_parens
from .context import FunctionContext
from .intrinsics.registry import CallSite
from .naming import c_identifier
from .operators import Operators
from .values import ArrayValue, Expr, StaticValue, TupleValue, Value

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
           ast.Mod: "%", ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
           ast.LShift: "<<", ast.RShift: ">>"}
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
            ast.NotEq: "!="}
_ARRAY_ATTRIBUTES = ("shape", "size", "ndim")


def binary_operator(op: ast.operator) -> str:
    """Symbol of a Python binary operator (``+``, ``//``...)."""
    return _BINARY[type(op)]


def is_device_function(obj: Any) -> bool:
    """True for a function decorated with ``@jit(device=True)``."""
    return getattr(obj, "__unigpu_device__", False) is True


def is_kernel(obj: Any) -> bool:
    """True for a kernel decorated with ``@jit``."""
    return getattr(obj, "__unigpu_kernel__", False) is True


class ExpressionTranslator:
    """Expression visitor: each AST node becomes a :class:`Value`.

    :param operators: lowers the operators of the expressions.
    """

    def __init__(self, ctx: FunctionContext, operators: Operators):
        self.ctx = ctx
        self.operators = operators

    # -- entry points -------------------------------------------------------------------
    def value(self, node: ast.expr) -> Value:
        """Value of any expression."""
        visitor = getattr(self, "visit_" + type(node).__name__, None)
        if visitor is None:
            raise self.ctx.error("Python expression not supported in a kernel: "
                                 f"{type(node).__name__}", node)
        return visitor(node)

    def scalar(self, node: ast.expr, what: str = "a scalar value") -> Expr:
        """Non-void scalar value.

        :raises TranslationError: if the expression is not a scalar.
        """
        value = self.value(node)
        if not isinstance(value, Expr) or value.is_void:
            raise self.ctx.error(f"{what} is expected here", node)
        return value

    def integer(self, node: ast.expr, what: str = "an integer") -> Expr:
        """Integer (or boolean) scalar value."""
        value = self.scalar(node)
        if value.ty.is_float:
            raise self.ctx.error(f"{what} is expected here (type found: {value.ty})", node)
        return value

    def const_int(self, node: ast.expr, what: str) -> int:
        """Integer constant known at compile time."""
        value = self.value(node)
        if isinstance(value, Expr) and isinstance(value.const, int) \
                and not isinstance(value.const, bool):
            return value.const
        raise self.ctx.error(f"{what} is expected here (a constant known at compile time: "
                             "a literal or a global variable of the module)", node)

    def dtype(self, node: ast.expr) -> T.ScalarType:
        """Scalar type designated by an expression (``gpu.float32``, ``np.int32``, ``'f4'``...)."""
        value = self.value(node)
        if isinstance(value, StaticValue) and value.obj is not None:
            obj = value.obj
            for python_type, scalar in ((bool, T.BOOL), (int, T.INT64),
                                        (float, self.ctx.default_float)):
                if obj is python_type:
                    return scalar
            try:
                return T.scalar_from_dtype(obj)
            except (TypeError, TranslationError):
                pass
        raise self.ctx.error("unknown element type (use for instance gpu.float32)", node)

    def element(self, array: ArrayValue, index: ast.expr, node: ast.AST) -> Expr:
        """Element ``array[index]`` (linearized access in C order)."""
        indices = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        if any(isinstance(i, ast.Slice) for i in indices):
            raise self.ctx.error("slices (a[i:j]) are not supported in a kernel",
                                 node)
        if len(indices) != array.ndim:
            raise self.ctx.error(f"this array has {array.ndim} dimension(s): it needs "
                                 f"{array.ndim} index(es), {len(indices)} given", node)
        codes = [self.integer(i, "an integer index").code for i in indices]
        return Expr(f"{array.ptr}[{self._linear_offset(array, codes)}]", array.dtype,
                    lvalue=not array.aty.read_only)

    @staticmethod
    def _linear_offset(array: ArrayValue, codes: Sequence[str]) -> str:
        offset = strip_parens(codes[0])
        for extent, code in zip(array.shape[1:], codes[1:]):
            offset = f"{parenthesize(offset)} * {extent.code} + {parenthesize(code)}"
        return offset

    # -- name resolution ----------------------------------------------------------------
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
        return StaticValue(obj)

    def _literal(self, value: Any, ty: T.ScalarType, weak: bool) -> Expr:
        return Expr(self.ctx.dialect.literal(value, ty), ty, weak, const=value)

    # -- visitors ---------------------------------------------------------------------
    def visit_Constant(self, node: ast.Constant) -> Value:
        if isinstance(node.value, str):
            return StaticValue(node.value)
        if node.value is None or isinstance(node.value, (complex, bytes)):
            raise self.ctx.error(f"constant not supported in a kernel: {node.value!r}", node)
        return self.classify(node.value)

    def visit_Name(self, node: ast.Name) -> Value:
        name, scope = node.id, self.ctx.scope
        array = scope.array(name)
        if array is not None:
            return array
        variable = scope.variable(name)
        if variable is not None:
            self.ctx.check_defined(name, node)
            return Expr(c_identifier(name), variable.ty, variable.weak and not variable.fixed,
                        lvalue=True)
        if name in self.ctx.source.assigned_names:
            # Local variable not typed yet: it will be at the next pass.
            self.ctx.note_untyped_read()
            return Expr(c_identifier(name), T.INT32, weak=True)
        obj = self.ctx.source.lookup(name)
        if self.ctx.source.is_missing(obj):
            raise self.ctx.error(f"unknown name: '{name}'", node)
        return self.classify(obj)

    def visit_Attribute(self, node: ast.Attribute) -> Value:
        base = self.value(node.value)
        if isinstance(base, ArrayValue):
            return self._array_attribute(base, node)
        if not isinstance(base, StaticValue):
            raise self.ctx.error(f"unsupported attribute: .{node.attr}", node)
        handler = self.ctx.registry.attribute(base.obj)
        if handler is not None:
            return handler.lower_attribute(base.obj, node.attr, self.ctx, node)
        try:
            return self.classify(getattr(base.obj, node.attr))
        except AttributeError:
            raise self.ctx.error(f"unknown attribute: {node.attr}", node) from None

    def _array_attribute(self, array: ArrayValue, node: ast.Attribute) -> Value:
        attr = node.attr
        if attr == "shape":
            return TupleValue(array.shape)
        if attr == "ndim":
            return Expr(str(array.ndim), T.INT32, const=array.ndim)
        if attr == "size":
            if all(extent.is_const for extent in array.shape):
                size = int(np.prod([extent.const for extent in array.shape]))
                return Expr(str(size), T.INT32, const=size)
            if array.ndim == 1:
                return array.shape[0]
            return Expr("(" + " * ".join(e.code for e in array.shape) + ")", T.INT32)
        raise self.ctx.error(f"unsupported array attribute: .{attr} (available: "
                             f"{', '.join(_ARRAY_ATTRIBUTES)})", node)

    def visit_Subscript(self, node: ast.Subscript) -> Value:
        base = self.value(node.value)
        if isinstance(base, TupleValue):
            position = self.const_int(node.slice, "a constant tuple index")
            if not -len(base.items) <= position < len(base.items):
                raise self.ctx.error("tuple index out of range", node)
            return base.items[position]
        if not isinstance(base, ArrayValue):
            raise self.ctx.error("only arrays and tuples can be indexed", node)
        return self.element(base, node.slice, node)

    def visit_Tuple(self, node: ast.Tuple) -> Value:
        return TupleValue(tuple(self.scalar(e) for e in node.elts))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Value:
        operand = self.scalar(node.operand)
        if isinstance(node.op, ast.Not):
            return self.operators.logical_not(operand)
        if isinstance(node.op, ast.USub):
            return self.operators.negate(operand)
        if isinstance(node.op, ast.Invert):
            return self.operators.invert(operand)
        return operand  # ast.UAdd

    def visit_BinOp(self, node: ast.BinOp) -> Value:
        if type(node.op) not in _BINARY:
            raise self.ctx.error("unsupported operator (@: matrix product)", node)
        return self.operators.binary(binary_operator(node.op), self.scalar(node.left),
                                     self.scalar(node.right))

    def visit_Compare(self, node: ast.Compare) -> Value:
        parts: List[Expr] = []
        left = self.scalar(node.left)
        for op, right_node in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE:
                raise self.ctx.error("unsupported comparison (is, in...)", node)
            right = self.scalar(right_node)
            parts.append(self.operators.compare(_COMPARE[type(op)], left, right))
            left = right
        return self.operators.conjunction(parts)

    def visit_BoolOp(self, node: ast.BoolOp) -> Value:
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        return self.operators.conjunction([self.scalar(v) for v in node.values], joiner)

    def visit_IfExp(self, node: ast.IfExp) -> Value:
        return self.operators.conditional(self.scalar(node.test, "a condition"),
                                          self.scalar(node.body), self.scalar(node.orelse))

    def visit_Call(self, node: ast.Call) -> Value:
        callee = self.value(node.func)
        if not isinstance(callee, StaticValue):
            raise self.ctx.error("unsupported function call", node)
        obj = callee.obj
        name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", repr(obj))
        intrinsic = self.ctx.registry.call(obj)
        if intrinsic is not None:
            return intrinsic.lower(CallSite(node, name, self.ctx, self))
        if is_device_function(obj):
            return self._device_call(obj, node)
        if is_kernel(obj):
            raise self.ctx.error(f"{name} is a kernel: a kernel cannot call another "
                                 "one (use @jit(device=True))", node)
        raise self.ctx.error(f"function not supported in a kernel: {name}() (called functions "
                             "must be decorated with @unigpu.jit(device=True))",
                             node)

    def _device_call(self, function: Any, node: ast.Call) -> Value:
        if node.keywords:
            raise self.ctx.error("device functions do not accept keyword arguments", node)
        arguments = []
        for arg in node.args:
            value = self.value(arg)
            if not isinstance(value, (ArrayValue, Expr)) or \
                    (isinstance(value, Expr) and value.is_void):
                raise self.ctx.error("unsupported argument for a device function", arg)
            arguments.append(value)
        callee = self.ctx.program.specialize(function, arguments, node, self.ctx)
        if callee not in self.ctx.state.callees:
            self.ctx.state.callees.append(callee)
        codes: List[str] = []
        for value, ty in zip(arguments, callee.param_types):
            if isinstance(value, ArrayValue):
                codes.append(value.ptr)
                codes.extend(extent.code for extent in value.shape)
            else:
                codes.append(self.ctx.coerce(value, ty))
        codes.extend(self.ctx.dialect.device_geometry_arguments())
        return Expr(f"{callee.cname}({', '.join(codes)})", callee.return_type)

