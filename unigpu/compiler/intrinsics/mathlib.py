"""Math functions of ``math`` and ``numpy``."""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence, Tuple

import numpy as np

from .. import types as T
from ..values import CExpression, Value
from .registry import CallSite, Intrinsic, IntrinsicRegistry

#: C name → (arity, matching Python functions).
FLOAT_FUNCTIONS: Mapping[str, Tuple[int, Sequence[Callable]]] = {
    "sqrt": (1, (math.sqrt, np.sqrt)), "exp": (1, (math.exp, np.exp)),
    "exp2": (1, (np.exp2,)), "log": (1, (math.log, np.log)),
    "log2": (1, (math.log2, np.log2)), "log10": (1, (math.log10, np.log10)),
    "sin": (1, (math.sin, np.sin)), "cos": (1, (math.cos, np.cos)),
    "tan": (1, (math.tan, np.tan)), "asin": (1, (math.asin, np.arcsin)),
    "acos": (1, (math.acos, np.arccos)), "atan": (1, (math.atan, np.arctan)),
    "sinh": (1, (math.sinh, np.sinh)), "cosh": (1, (math.cosh, np.cosh)),
    "tanh": (1, (math.tanh, np.tanh)), "asinh": (1, (math.asinh, np.arcsinh)),
    "acosh": (1, (math.acosh, np.arccosh)), "atanh": (1, (math.atanh, np.arctanh)),
    "fabs": (1, (math.fabs, np.fabs)), "floor": (1, (np.floor,)),
    "ceil": (1, (np.ceil,)), "trunc": (1, (np.trunc,)),
    "log1p": (1, (math.log1p, np.log1p)), "expm1": (1, (math.expm1, np.expm1)),
    "erf": (1, (math.erf,)), "erfc": (1, (math.erfc,)),
    "atan2": (2, (math.atan2, np.arctan2)), "pow": (2, (math.pow, np.power)),
    "hypot": (2, (math.hypot, np.hypot)), "fmod": (2, (math.fmod, np.fmod)),
    "copysign": (2, (math.copysign, np.copysign)),
}

#: ``math.floor`` & co. return an integer in Python (int64, as in numba).
INTEGER_ROUNDING: Mapping[Callable, str] = {math.floor: "floor", math.ceil: "ceil",
                                            math.trunc: "trunc"}

PREDICATES: Mapping[Callable, str] = {
    math.isnan: "isnan", np.isnan: "isnan", math.isinf: "isinf", np.isinf: "isinf",
    math.isfinite: "isfinite", np.isfinite: "isfinite",
}

#: Constants of ``math`` and ``numpy`` (resolved as weak floats).
CONSTANTS = ("pi", "e", "tau", "inf", "nan")


class MathFunction(Intrinsic):
    """Float function: arguments converted to float, float result.

    :param cname: C name of the function.
    :param arity: number of arguments.
    """

    def __init__(self, cname: str, arity: int):
        """Keep the name and the number of arguments."""
        self.cname = cname
        self.arity = arity

    def lower(self, site: CallSite) -> Value:
        """Integers become floats of the default type, unless another argument is a float: they then
        adapt to it."""
        site.expect_arity(self.arity)
        args = site.scalars()
        default = site.ctx.default_float
        typed = [(a.ty, a.weak) if a.ty.is_float else (default, True) for a in args]
        ty, weak = T.unify_all(typed, default)
        if not any(a.ty.is_float for a in args):
            weak = False
        code = site.ctx.dialect.math_call(self.cname, [site.ctx.coerce(a, ty) for a in args])
        return CExpression(code, ty, weak)


class IntegerRounding(Intrinsic):
    """``math.floor(x)`` → ``(long)floor(x)``.

    :param cname: C name of the function.
    """

    def __init__(self, cname: str):
        """Keep the name."""
        self.cname = cname

    def lower(self, site: CallSite) -> Value:
        """Leave an integer as it is."""
        site.expect_arity(1)
        (arg,) = site.scalars()
        if not arg.ty.is_float:
            return arg
        return CExpression(site.ctx.dialect.cast(f"{self.cname}({arg.code})", T.INT64), T.INT64)


class FloatPredicate(Intrinsic):
    """``math.isnan(x)`` & co.; always false (or true for isfinite) on an integer.

    :param cname: C name of the function.
    """

    def __init__(self, cname: str):
        """Keep the name."""
        self.cname = cname

    def lower(self, site: CallSite) -> Value:
        """Give a constant for an integer."""
        site.expect_arity(1)
        (arg,) = site.scalars()
        if not arg.ty.is_float:
            value = self.cname == "isfinite"
            return CExpression(site.ctx.dialect.literal(value, T.BOOL), T.BOOL, const=value)
        return CExpression(f"((bool){self.cname}({arg.code}))", T.BOOL)


def register(registry: IntrinsicRegistry) -> None:
    """Register the math functions.

    :param registry: where they are registered.
    """
    for cname, (arity, functions) in FLOAT_FUNCTIONS.items():
        for function in functions:
            registry.register(function, MathFunction(cname, arity))
    for function, cname in INTEGER_ROUNDING.items():
        registry.register(function, IntegerRounding(cname))
    for function, cname in PREDICATES.items():
        registry.register(function, FloatPredicate(cname))
