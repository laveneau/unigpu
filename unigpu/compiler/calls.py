"""Translation of the calls: primitives and device functions."""

from __future__ import annotations

import ast
from typing import Any, List, Sequence, Union

from ..errors import TranslationError
from .context import FunctionContext
from .intrinsics.registry import IntrinsicCall
from .program import RecursiveCallError
from .translated import TranslatedFunction
from .translators import Expressions, NodeVisitor
from .values import ArrayValue, CExpression, Expr, StaticValue, Value, VoidCall

Argument = Union[Expr, ArrayValue]


def is_device_function(obj: Any) -> bool:
    """True for a function decorated with ``@jit(device=True)``."""
    return getattr(obj, "__unigpu_device__", False) is True


def is_kernel(obj: Any) -> bool:
    """True for a kernel decorated with ``@jit``."""
    return getattr(obj, "__unigpu_kernel__", False) is True


def _name_of(obj: Any) -> str:
    return str(getattr(obj, "__qualname__", None) or getattr(obj, "__name__", repr(obj)))


class CallVisitor(NodeVisitor):
    """Calls of the primitives (:class:`IntrinsicRegistry`) and of the device functions."""

    node_types = (ast.Call,)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_Call(self, node: ast.Call, expressions: Expressions) -> Value:
        callee = expressions.value(node.func)
        if not isinstance(callee, StaticValue):
            raise self.ctx.error("unsupported function call", node)
        obj, intrinsic = callee.obj, self.ctx.registry.call(callee.obj)
        if intrinsic is not None:
            return intrinsic.lower(IntrinsicCall(node, _name_of(obj), self.ctx, expressions))
        if is_device_function(obj):
            return self._device_call(obj, node, expressions)
        raise self._unsupported(obj, node)

    def _unsupported(self, obj: Any, node: ast.Call) -> TranslationError:
        """Error for the call of a kernel or of a plain Python function."""
        name = _name_of(obj)
        if is_kernel(obj):
            return self.ctx.error(f"{name} is a kernel: a kernel cannot call another "
                                  "one (use @jit(device=True))", node)
        return self.ctx.error(f"function not supported in a kernel: {name}() (called functions "
                              "must be decorated with @unigpu.jit(device=True))", node)

    def _device_call(self, function: Any, node: ast.Call, expressions: Expressions) -> Value:
        if node.keywords:
            raise self.ctx.error("device functions do not accept keyword arguments", node)
        arguments = [self._argument(arg, expressions) for arg in node.args]
        callee = self._specialized(function, arguments, node)
        if callee not in self.ctx.state.callees:
            self.ctx.state.callees.append(callee)
        return _call(callee, [*self._argument_codes(arguments), *self._hidden_codes(callee)])

    def _hidden_codes(self, callee: TranslatedFunction) -> List[str]:
        """C arguments giving the position of the thread: in the grid, and in its warp if
        ``callee`` uses it (the caller then uses it too)."""
        dialect = self.ctx.dialect
        if not callee.uses_warps:
            return dialect.device_geometry_arguments()
        self.ctx.state.uses_warps = True
        return dialect.device_geometry_arguments() + dialect.warps.device_arguments()

    def _argument(self, node: ast.expr, expressions: Expressions) -> Argument:
        """Value of an argument of a device function: an array or a scalar."""
        value = expressions.value(node)
        if not isinstance(value, (ArrayValue, Expr)):
            raise self.ctx.error("unsupported argument for a device function", node)
        return value

    def _specialized(self, function: Any, arguments: Sequence[Argument],
                     node: ast.Call) -> TranslatedFunction:
        """``function`` translated for the types of ``arguments``."""
        try:
            return self.ctx.program.specialize(function, arguments)
        except RecursiveCallError:
            raise self.ctx.error("recursive functions are not supported on GPUs",
                                 node) from None

    def _argument_codes(self, arguments: Sequence[Argument]) -> List[str]:
        """C arguments of the call: each array is passed with its dimensions; the
        function is specialized for the types of the arguments, which keep their type."""
        codes: List[str] = []
        for value in arguments:
            if isinstance(value, ArrayValue):
                codes.append(value.ptr)
                codes.extend(extent.code for extent in value.shape)
            else:
                codes.append(self.ctx.coerce(value, value.ty))
        return codes


def _call(callee: TranslatedFunction, codes: Sequence[str]) -> Value:
    """Call of ``callee`` with the C arguments ``codes``: an expression of its return type."""
    call = f"{callee.cname}({', '.join(codes)})"
    if callee.return_type is None:
        return VoidCall(call)
    return CExpression(call, callee.return_type)
