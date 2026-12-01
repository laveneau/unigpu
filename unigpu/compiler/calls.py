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
    """Recognize a function decorated with ``@jit(device=True)``.

    :param obj: any object.
    :return: true for a device function.
    """
    return getattr(obj, "__unigpu_device__", False) is True


def is_kernel(obj: Any) -> bool:
    """Recognize a kernel decorated with ``@jit``.

    :param obj: any object.
    :return: true for a kernel.
    """
    return getattr(obj, "__unigpu_kernel__", False) is True


def _name_of(obj: Any) -> str:
    """Name an object for a message.

    :param obj: what a kernel calls.
    :return: its qualified name, otherwise its name or its representation.
    """
    return str(getattr(obj, "__qualname__", None) or getattr(obj, "__name__", repr(obj)))


class CallVisitor(NodeVisitor):
    """Calls of the primitives (:class:`IntrinsicRegistry`) and of the device functions.

    :param ctx: context of the function.
    """

    node_types = (ast.Call,)

    def __init__(self, ctx: FunctionContext):
        """Keep the context."""
        self.ctx = ctx

    def visit_Call(self, node: ast.Call, expressions: Expressions) -> Value:
        """Translate a call; the registry of the primitives comes first.

        :param node: the call.
        :param expressions: translates the function and the arguments.
        :return: the result.
        :raises TranslationError: if the function cannot be called in a kernel.
        """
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
        """Explain why a function cannot be called.

        :param obj: a kernel, or a plain Python function.
        :param node: the call.
        :return: the error to raise.
        """
        name = _name_of(obj)
        if is_kernel(obj):
            return self.ctx.error(f"{name} is a kernel: a kernel cannot call another "
                                  "one (use @jit(device=True))", node)
        return self.ctx.error(f"function not supported in a kernel: {name}() (called functions "
                              "must be decorated with @unigpu.jit(device=True))", node)

    def _device_call(self, function: Any, node: ast.Call, expressions: Expressions) -> Value:
        """Translate the call of a device function, which the program will contain.

        :param function: the device function.
        :param node: the call.
        :param expressions: translates the arguments.
        :return: the result.
        :raises TranslationError: for keyword arguments.
        """
        if node.keywords:
            raise self.ctx.error("device functions do not accept keyword arguments", node)
        arguments = [self._argument(arg, expressions) for arg in node.args]
        callee = self._specialized(function, arguments, node)
        if callee not in self.ctx.state.callees:
            self.ctx.state.callees.append(callee)
        return _call(callee, [*self._argument_codes(arguments), *self._hidden_codes(callee)])

    def _hidden_codes(self, callee: TranslatedFunction) -> List[str]:
        """Write the position of the thread: in the grid, and in its warp if the called function
        uses it (the caller then uses it too).

        :param callee: the translated device function.
        :return: C arguments that do not exist in Python.
        """
        dialect = self.ctx.dialect
        if not callee.uses_warps:
            return dialect.device_geometry_arguments()
        self.ctx.state.uses_warps = True
        return dialect.device_geometry_arguments() + dialect.warps.device_arguments()

    def _argument(self, node: ast.expr, expressions: Expressions) -> Argument:
        """Translate an argument of a device function.

        :param node: the argument.
        :param expressions: translates it.
        :return: an array or a scalar.
        :raises TranslationError: for another value.
        """
        value = expressions.value(node)
        if not isinstance(value, (ArrayValue, Expr)):
            raise self.ctx.error("unsupported argument for a device function", node)
        return value

    def _specialized(self, function: Any, arguments: Sequence[Argument],
                     node: ast.Call) -> TranslatedFunction:
        """Translate a device function for the types of its arguments.

        :param function: the device function.
        :param arguments: arguments of the call.
        :param node: the call.
        :return: the translated function.
        :raises TranslationError: if the function is recursive.
        """
        try:
            return self.ctx.program.specialize(function, arguments)
        except RecursiveCallError:
            raise self.ctx.error("recursive functions are not supported on GPUs",
                                 node) from None

    def _argument_codes(self, arguments: Sequence[Argument]) -> List[str]:
        """Write the arguments of the call: each array is passed with its dimensions.

        The function is specialized for the types of the arguments, which keep their type.

        :param arguments: arguments of the call.
        :return: C arguments.
        """
        codes: List[str] = []
        for value in arguments:
            if isinstance(value, ArrayValue):
                codes.append(value.ptr)
                codes.extend(extent.code for extent in value.shape)
            else:
                codes.append(self.ctx.coerce(value, value.ty))
        return codes


def _call(callee: TranslatedFunction, codes: Sequence[str]) -> Value:
    """Write a call.

    :param callee: the called function.
    :param codes: its C arguments.
    :return: an expression of its return type, or a call without value.
    """
    call = f"{callee.cname}({', '.join(codes)})"
    if callee.return_type is None:
        return VoidCall(call)
    return CExpression(call, callee.return_type)
