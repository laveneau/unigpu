"""Built-in functions: ``min``, ``max``, ``abs``, ``len``, ``print``, type conversions."""

from __future__ import annotations

import builtins
import functools
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import numpy as np

from .. import types as T
from ..text import strip_parens
from ..values import (ArrayValue, CExpression, Expr, StaticValue, TupleValue, Value,
                      VoidCall)
from .registry import CallSite, Intrinsic, IntrinsicRegistry

if TYPE_CHECKING:  # pragma: no cover
    from ..context import FunctionContext


class MinMax(Intrinsic):
    """``min(a, b, ...)`` / ``max(a, b, ...)`` (and ``np.minimum`` / ``np.maximum``).

    :param function: ``min`` or ``max``.
    """

    def __init__(self, function: str):
        """Keep the name of the C function for integers."""
        self.function = function

    def lower(self, site: CallSite) -> Value:
        """Nest the calls in the common type: ``fmin(fmin(a, b), c)`` for floats."""
        if len(site.args) < 2 or site.node.keywords:
            raise site.error(f"{site.name}() expects at least two scalar arguments")
        args = site.scalars()
        ty, weak = T.unify_all(((a.ty, a.weak) for a in args), site.ctx.default_float)
        ty = T.INT32 if ty.is_bool else ty
        cfunction = ("f" + self.function) if ty.is_float else self.function
        code = functools.reduce(
            lambda code, arg: f"{cfunction}({code}, {site.ctx.coerce(arg, ty)})",
            args[1:], site.ctx.coerce(args[0], ty))
        return CExpression(code, ty, weak)


class Absolute(Intrinsic):
    """``abs(x)`` → ``fabs`` (floats) or ``abs`` (signed integers)."""

    def lower(self, site: CallSite) -> Value:
        """Leave an unsigned integer as it is."""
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
        """Give the number of items of a tuple, as a constant."""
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

    def __init__(self, target: Callable[[FunctionContext], T.ScalarType]):
        """Keep the function, called for each conversion."""
        self._target = target

    def lower(self, site: CallSite) -> Value:
        """Convert a constant directly, with NumPy; a boolean tells whether the value differs from
        0."""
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
        """Always raise an error: the loops translate their own ``range``."""
        raise site.error("range() can only be used in a \"for ... in range(...)\" loop")


class Print(Intrinsic):
    """``print(...)`` → ``printf`` (OpenCL). Unavailable in Metal."""

    _OPTIONS = ("sep", "end")

    def lower(self, site: CallSite) -> Value:
        """Put the text of the arguments in the format of ``printf``; its values are the scalars."""
        dialect = site.ctx.dialect
        if not dialect.supports_printf:
            dialect.printf("", ())  # raises an explanatory error
        sep, end = self._options(site)
        formats, arguments = self._formats(site)
        return VoidCall(dialect.printf('"' + sep.join(formats) + end + '"', arguments))

    def _options(self, site: CallSite) -> Tuple[str, str]:
        """Read the separator and the end of the line.

        :param site: call of ``print``.
        :return: both texts, escaped for C.
        :raises TranslationError: for another keyword argument, or one that is not a string.
        """
        options = {"sep": " ", "end": "\n"}
        for key, node in site.keyword_args().items():
            text = self._text(site.expressions.value(node))
            if key not in self._OPTIONS or text is None:
                raise site.error("print(): only the sep='...' and end='...' arguments are "
                                 "accepted")
            options[key] = text
        return self._escape(options["sep"]), self._escape(options["end"])

    def _formats(self, site: CallSite) -> Tuple[List[str], List[str]]:
        """Read the positional arguments.

        :param site: call of ``print``.
        :return: the format of each argument, and the C values of those that are not text.
        """
        formats: List[str] = []
        arguments: List[str] = []
        for node in site.args:
            fmt, values = self._piece(site, site.expressions.value(node))
            formats.append(fmt)
            arguments.extend(values)
        return formats, arguments

    def _piece(self, site: CallSite, value: Value) -> Tuple[str, List[str]]:
        """Format an argument.

        :param site: call of ``print``.
        :param value: the argument.
        :return: its format, and its C value unless it is text.
        :raises TranslationError: for an argument neither scalar nor string.
        """
        text = self._text(value)
        if text is not None:
            return self._escape(text), []
        if isinstance(value, Expr):
            fmt, argument = self._format(value)
            return fmt, [argument]
        raise site.error("print() only accepts scalars and strings")

    @staticmethod
    def _text(value: Value) -> Optional[str]:
        """Recognize a string.

        :param value: any value.
        :return: the string, ``None`` for anything else.
        """
        if isinstance(value, StaticValue) and isinstance(value.obj, str):
            return value.obj
        return None

    @staticmethod
    def _escape(text: str) -> str:
        """Escape a text for a format of ``printf``.

        :param text: the text.
        :return: the text, without the quotes of the C literal.
        """
        return (text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                .replace("%", "%%"))

    @staticmethod
    def _format(value: Expr):
        """Choose the format of a scalar, and convert it if needed.

        :param value: the scalar.
        :return: the format, and the C value to print.
        """
        ty, code = value.ty, strip_parens(value.code)
        if ty.is_float:
            return "%f", (f"(float)({code})" if ty == T.FLOAT16 else code)
        if ty.is_bool or (ty.is_signed and ty.bits <= 32):
            return "%d", f"(int)({code})"
        if ty.is_unsigned and ty.bits <= 32:
            return "%u", f"(uint)({code})"
        return ("%ld" if ty.is_signed else "%lu"), code


def _fixed(ty: T.ScalarType) -> Callable[[FunctionContext], T.ScalarType]:
    """Make the target of a conversion to a type that does not depend on the dialect.

    :param ty: the type.
    :return: function giving this type for any context.
    """
    return lambda ctx: ty


def _default_float(ctx: FunctionContext) -> T.ScalarType:
    """Find the type of a Python float: target of the conversion ``float(x)``.

    :param ctx: context of the function.
    :return: the type, which depends on the dialect.
    """
    return ctx.default_float


def builtin_functions() -> Sequence[Tuple[object, Intrinsic]]:
    """List the built-in functions (and their NumPy equivalents).

    :return: each function with its translator.
    """
    return ((builtins.min, MinMax("min")), (np.minimum, MinMax("min")),
            (builtins.max, MinMax("max")), (np.maximum, MinMax("max")),
            (builtins.abs, Absolute()), (np.abs, Absolute()), (np.absolute, Absolute()),
            (builtins.len, Length()), (builtins.range, RangeOutsideLoop()),
            (builtins.print, Print()), (builtins.int, Conversion(_fixed(T.INT64))),
            (builtins.float, Conversion(_default_float)),
            (builtins.bool, Conversion(_fixed(T.BOOL))))


def register(registry: IntrinsicRegistry) -> None:
    """Register the built-in functions and the type conversions.

    :param registry: where they are registered.
    """
    for function, intrinsic in builtin_functions():
        registry.register(function, intrinsic)
    for scalar in T.SCALAR_TYPES:
        registry.register(scalar.np_dtype.type, Conversion(_fixed(scalar)))
