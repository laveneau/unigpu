"""Python operators translated to C, with Python's semantics.

Python / C differences handled here:

* ``/`` is always a float division;
* ``//`` rounds towards -∞ and ``%`` takes the sign of the divisor (in C:
  truncation towards 0), hence helper functions for signed integers;
* ``**`` on integers is an exact integer power.
"""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from typing import Callable, ClassVar, Dict, Optional, Sequence

from . import types as T
from .coerce import python_value
from .context import FunctionContext
from .values import CExpression, Expr

ARITHMETIC = ("+", "-", "*")
BITWISE = ("&", "|", "^")
SHIFTS = ("<<", ">>")

_FOLDABLE: Dict[str, Callable] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv,
    "%": operator.mod, "<<": operator.lshift, ">>": operator.rshift,
    "&": operator.and_, "|": operator.or_, "^": operator.xor,
}


def _floordiv_helper(cty: str) -> str:
    return f"""\
{cty} _ug_floordiv_{cty}({cty} a, {cty} b) {{
    // Python-style integer division (rounding towards -infinity)
    {cty} q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
    return q;
}}"""


def _mod_helper(cty: str, remainder: str) -> str:
    return f"""\
{cty} _ug_mod_{cty}({cty} a, {cty} b) {{
    // Python-style modulo (the result has the sign of b)
    {cty} r = {remainder};
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}}"""


def _ipow_helper(cty: str) -> str:
    return f"""\
{cty} _ug_ipow_{cty}({cty} base, {cty} exponent) {{
    // integer power by fast exponentiation
    {cty} result = 1;
    while (exponent > 0) {{
        if (exponent & 1) result *= base;
        base *= base;
        exponent >>= 1;
    }}
    return result;
}}"""


def _power_of_two_exponent(value) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0 \
            and value & (value - 1) == 0:
        return value.bit_length() - 1
    return None


class Operators(ABC):
    """Unary, binary, comparison and logical operators, on scalar values."""

    @abstractmethod
    def binary(self, op: str, a: Expr, b: Expr) -> Expr:
        """Expression ``a op b``.

        :raises TranslationError: for a bitwise operator on floats.
        """

    @abstractmethod
    def negate(self, v: Expr) -> Expr:
        """``-v``."""

    @abstractmethod
    def logical_not(self, v: Expr) -> Expr:
        """``not v``."""

    @abstractmethod
    def invert(self, v: Expr) -> Expr:
        """``~v`` (integers only)."""

    @abstractmethod
    def compare(self, op: str, a: Expr, b: Expr) -> Expr:
        """``a op b`` (op ∈ <, <=, >, >=, ==, !=), in the common type of the operands."""

    @abstractmethod
    def conjunction(self, parts: Sequence[Expr], joiner: str = " && ") -> Expr:
        """Logical combination of comparisons or conditions."""

    @abstractmethod
    def conditional(self, condition: Expr, a: Expr, b: Expr) -> Expr:
        """``a if condition else b``."""


class OperatorLowering(Operators):
    """Operators lowered to C, in the dialect of the function."""

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx
        self.dialect = ctx.dialect

    # -- binary --------------------------------------------------------------------
    def binary(self, op: str, a: Expr, b: Expr) -> Expr:
        ty, weak = T.unify((a.ty, a.weak), (b.ty, b.weak), self.ctx.default_float)
        folded = self._fold(op, a, b, ty, weak)
        if folded is not None:
            return folded
        if op in BITWISE and ty.is_bool:
            return CExpression(f"({a.code} {op} {b.code})", T.BOOL, weak)
        lowering = self._LOWERINGS.get(op, OperatorLowering._bitwise)
        return lowering(self, op, a, b, T.INT32 if ty.is_bool else ty, weak)

    def _true_division(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Expr:
        return self._simple("/", a, b, ty if ty.is_float else self.ctx.default_float, weak)

    def _simple(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Expr:
        return CExpression(f"({self.ctx.coerce(a, ty)} {op} {self.ctx.coerce(b, ty)})", ty, weak)

    def _fold(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Optional[Expr]:
        """Constant folding (essential for the sizes of shared arrays)."""
        if not (a.is_const and b.is_const) or op not in _FOLDABLE:
            return None
        try:
            value = _FOLDABLE[op](a.const, b.const)
        except (ZeroDivisionError, TypeError, ValueError):
            return None
        result_ty = T.INT32 if ty.is_bool else ty
        value = python_value(value, result_ty)
        return CExpression(self.dialect.literal(value, result_ty), result_ty, weak, const=value)

    def _division(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Expr:
        ca, cb = self.ctx.coerce(a, ty), self.ctx.coerce(b, ty)
        if ty.is_unsigned:
            return CExpression(f"({ca} {'/' if op == '//' else '%'} {cb})", ty, weak)
        if ty.is_float:
            if op == "//":
                return CExpression(f"floor({ca} / {cb})", ty, weak)
            helper = self._helper("_ug_mod", ty, lambda c: _mod_helper(c, "fmod(a, b)"))
            return CExpression(f"{helper}({ca}, {cb})", ty, weak)
        shift = _power_of_two_exponent(b.const)
        if shift is not None:
            # power-of-2 divisor: shift/mask, exact even for a < 0
            code = f"({ca} >> {shift})" if op == "//" else f"({ca} & {b.const - 1})"
            return CExpression(code, ty, weak)
        if op == "//":
            helper = self._helper("_ug_floordiv", ty, _floordiv_helper)
        else:
            helper = self._helper("_ug_mod", ty, lambda c: _mod_helper(c, "a % b"))
        return CExpression(f"{helper}({ca}, {cb})", ty, weak)

    def _power(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Expr:
        if ty.is_float:
            if b.const == 2 and not a.is_const and a.code.isidentifier():
                return CExpression(f"({a.code} * {a.code})", ty, weak)
            return CExpression(f"pow({self.ctx.coerce(a, ty)}, {self.ctx.coerce(b, ty)})", ty, weak)
        helper = self._helper("_ug_ipow", ty, _ipow_helper)
        arguments = f"{self.ctx.coerce(a, ty)}, {self.ctx.coerce(b, ty)}"
        return CExpression(f"{helper}({arguments})", ty, weak)

    def _bitwise(self, op: str, a: Expr, b: Expr, ty: T.ScalarType, weak: bool) -> Expr:
        if not ty.is_int:
            raise self.ctx.error(f"operator {op} only applies to integers")
        right = b.code if op in SHIFTS else self.ctx.coerce(b, ty)
        return CExpression(f"({self.ctx.coerce(a, ty)} {op} {right})", ty, weak)

    _LOWERINGS: ClassVar[Dict[str, Callable]] = {}

    def _helper(self, prefix: str, ty: T.ScalarType, template: Callable[[str], str]) -> str:
        cty = self.dialect.ctype(ty)
        name = f"{prefix}_{cty}"
        return self.ctx.require_helper(name, template(cty))

    # -- unary ---------------------------------------------------------------------
    def negate(self, v: Expr) -> Expr:
        ty = T.INT32 if v.ty.is_bool else v.ty
        if v.is_const:
            value = -python_value(v.const, ty)
            return CExpression(self.dialect.literal(value, ty), ty, v.weak, const=value)
        return CExpression(f"(-{self.ctx.coerce(v, ty)})", ty, v.weak)

    def logical_not(self, v: Expr) -> Expr:
        value = None if not v.is_const else (not v.const)
        return CExpression(f"(!{v.code})", T.BOOL, const=value)

    def invert(self, v: Expr) -> Expr:
        ty = T.INT32 if v.ty.is_bool else v.ty
        if not ty.is_int:
            raise self.ctx.error("~ only applies to integers")
        return CExpression(f"(~{self.ctx.coerce(v, ty)})", ty, v.weak)

    # -- comparisons and logic ----------------------------------------------------------
    def compare(self, op: str, a: Expr, b: Expr) -> Expr:
        ty, _ = T.unify((a.ty, a.weak), (b.ty, b.weak), self.ctx.default_float)
        return CExpression(f"({self.ctx.coerce(a, ty)} {op} {self.ctx.coerce(b, ty)})", T.BOOL)

    def conjunction(self, parts: Sequence[Expr], joiner: str = " && ") -> Expr:
        codes = [p.code for p in parts]
        return CExpression(codes[0] if len(codes) == 1 else "(" + joiner.join(codes) + ")", T.BOOL)

    def conditional(self, condition: Expr, a: Expr, b: Expr) -> Expr:
        ty, weak = T.unify((a.ty, a.weak), (b.ty, b.weak), self.ctx.default_float)
        if a.ty.is_bool and b.ty.is_bool:
            ty = T.BOOL
        code = f"({condition.code} ? {self.ctx.coerce(a, ty)} : {self.ctx.coerce(b, ty)})"
        return CExpression(code, ty, weak)


OperatorLowering._LOWERINGS = {
    **dict.fromkeys(ARITHMETIC, OperatorLowering._simple),
    "/": OperatorLowering._true_division,
    "//": OperatorLowering._division,
    "%": OperatorLowering._division,
    "**": OperatorLowering._power,
}
