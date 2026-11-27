"""Built-in functions: ``min``, ``max``, ``abs``, ``len``, ``print``, type conversions."""

from __future__ import annotations

import builtins
from typing import Callable, List

import numpy as np

from .. import types as T
from ..text import strip_parens
from ..values import ArrayValue, CExpression, Expr, StaticValue, TupleValue, Value
from .registry import CallSite, Intrinsic, IntrinsicRegistry


class MinMax(Intrinsic):
    """``min(a, b, ...)`` / ``max(a, b, ...)`` (and ``np.minimum`` / ``np.maximum``)."""

    def __init__(self, function: str):
        self.function = function

    def lower(self, site: CallSite) -> Value:
        if len(site.args) < 2 or site.node.keywords:
            raise site.error(f"{site.name}() expects at least two scalar arguments")
        args = site.scalars()
        ty, weak = T.unify_all(((a.ty, a.weak) for a in args), site.ctx.default_float)
        if ty.is_bool:
            ty = T.INT32
        cfunction = ("f" + self.function) if ty.is_float else self.function
        code = site.ctx.coerce(args[0], ty)
        for arg in args[1:]:
            code = f"{cfunction}({code}, {site.ctx.coerce(arg, ty)})"
        return CExpression(code, ty, weak)


class Absolute(Intrinsic):
    """``abs(x)`` → ``fabs`` (floats) or ``abs`` (signed integers)."""

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(1)
        (arg,) = site.scalars()
        if arg.ty.is_float:
            return CExpression(f"fabs({arg.code})", arg.ty, arg.weak)
        if arg.ty.is_unsigned:
            return arg
        ty = T.INT32 if arg.ty.is_bool else arg.ty
        return CExpression(site.ctx.dialect.cast(f"abs({arg.code})", ty), ty, arg.weak)


class Length(Intrinsic):
    """``len(array)`` → first dimension."""

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(1)
        value = site.value(0)
        if isinstance(value, ArrayValue):
            return value.shape[0]
        if isinstance(value, TupleValue):
            n = len(value.items)
            return CExpression(str(n), T.INT64, const=n)
        raise site.error("len() expects an array")


class Conversion(Intrinsic):
    """Type conversion: ``int(x)``, ``float(x)``, ``np.float32(x)``, ``gpu.int32(x)``...

    :param target: returns the target type (it can depend on the dialect).
    """

    def __init__(self, target: Callable[[object], T.ScalarType]):
        self._target = target

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(1)
        ty = self._target(site.ctx)
        (arg,) = site.scalars()
        if ty.is_bool:
            return arg if arg.ty.is_bool else CExpression(f"({arg.code} != 0)", T.BOOL)
        if arg.is_const:
            value = ty.np_dtype.type(arg.const).item()
            return CExpression(site.ctx.dialect.literal(value, ty), ty, const=value)
        return CExpression(site.ctx.coerce(arg, ty), ty)


class RangeOutsideLoop(Intrinsic):
    """``range()`` only makes sense in ``for ... in range(...)``."""

    def lower(self, site: CallSite) -> Value:
        raise site.error("range() can only be used in a \"for ... in range(...)\" loop")


class Print(Intrinsic):
    """``print(...)`` → ``printf`` (OpenCL). Unavailable in Metal."""

    _OPTIONS = ("sep", "end")

    def lower(self, site: CallSite) -> Value:
        dialect = site.ctx.dialect
        if not dialect.supports_printf:
            dialect.printf("", ())  # raises an explanatory error
        options = {"sep": " ", "end": "\n"}
        for key, node in site.keyword_args().items():
            value = site.expressions.value(node)
            if key not in self._OPTIONS or not self._is_text(value):
                raise site.error("print(): only the sep='...' and end='...' arguments are "
                                 "accepted")
            options[key] = value.obj
        sep, end = self._escape(options["sep"]), self._escape(options["end"])
        formats: List[str] = []
        arguments: List[str] = []
        for node in site.args:
            value = site.expressions.value(node)
            if self._is_text(value):
                formats.append(self._escape(value.obj))
            elif isinstance(value, Expr) and not value.is_void:
                fmt, arg = self._format(value)
                formats.append(fmt)
                arguments.append(arg)
            else:
                raise site.error("print() only accepts scalars and strings")
        fmt = '"' + sep.join(formats) + end + '"'
        return CExpression.void(dialect.printf(fmt, arguments))

    @staticmethod
    def _is_text(value: Value) -> bool:
        return isinstance(value, StaticValue) and isinstance(value.obj, str)

    @staticmethod
    def _escape(text: str) -> str:
        return (text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                .replace("%", "%%"))

    @staticmethod
    def _format(value: Expr):
        ty, code = value.ty, strip_parens(value.code)
        if ty.is_float:
            return "%f", (f"(float)({code})" if ty == T.FLOAT16 else code)
        if ty.is_bool or (ty.is_signed and ty.bits <= 32):
            return "%d", f"(int)({code})"
        if ty.is_unsigned and ty.bits <= 32:
            return "%u", f"(uint)({code})"
        return ("%ld" if ty.is_signed else "%lu"), code


def register(registry: IntrinsicRegistry) -> None:
    """Register the built-in functions and the type conversions."""
    registry.register(builtins.min, MinMax("min"))
    registry.register(np.minimum, MinMax("min"))
    registry.register(builtins.max, MinMax("max"))
    registry.register(np.maximum, MinMax("max"))
    for function in (builtins.abs, np.abs, np.absolute):
        registry.register(function, Absolute())
    registry.register(builtins.len, Length())
    registry.register(builtins.range, RangeOutsideLoop())
    registry.register(builtins.print, Print())
    registry.register(builtins.int, Conversion(lambda ctx: T.INT64))
    registry.register(builtins.float, Conversion(lambda ctx: ctx.default_float))
    registry.register(builtins.bool, Conversion(lambda ctx: T.BOOL))
    for scalar in T.SCALAR_TYPES:
        registry.register(scalar.np_dtype.type, Conversion(lambda ctx, s=scalar: s))
