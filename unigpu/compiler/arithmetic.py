"""Binary operators of Python translated to C, with Python's semantics.

* ``/`` is always a float division;
* ``//`` rounds towards -∞ and ``%`` takes the sign of the divisor (in C:
  truncation towards 0), hence helper functions for signed integers;
* ``**`` on integers is an exact integer power.
"""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, ClassVar, Dict, Optional, Tuple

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

_FLOORDIV = """\
{cty} _ug_floordiv_{cty}({cty} a, {cty} b) {{
    // Python-style integer division (rounding towards -infinity)
    {cty} q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
    return q;
}}"""

_MOD = """\
{cty} _ug_mod_{cty}({cty} a, {cty} b) {{
    // Python-style modulo (the result has the sign of b)
    {cty} r = {remainder};
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}}"""
_INTEGER_MOD = _MOD.replace("{remainder}", "a % b")
_FLOAT_MOD = _MOD.replace("{remainder}", "fmod(a, b)")

_IPOW = """\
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
    """Find the exponent of a power of two.

    :param value: value of a constant, ``None`` if it is not known.
    :return: ``n`` if ``value`` is the integer ``2**n``, ``None`` otherwise.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value > 0 \
            and value & (value - 1) == 0:
        return value.bit_length() - 1
    return None


class BinaryOperation(ABC):
    """Binary operation being lowered: operator, operands, and type of the result."""

    op: str
    a: Expr
    b: Expr
    #: type of the result (never ``bool``: booleans compute as ``int32``)
    ty: T.ScalarType
    #: is the result weak (both operands are Python literals)?
    weak: bool

    def result(self, code: str) -> Expr:
        """Make the result of the operation.

        :param code: its C code.
        :return: expression that has the type of the result.
        """
        return CExpression(code, self.ty, self.weak)


@dataclass(frozen=True)
class TypedOperation(BinaryOperation):
    """Operator and operands, with the type of their result."""

    op: str
    a: Expr
    b: Expr
    ty: T.ScalarType
    weak: bool


class BinaryOperators(ABC):
    """Binary operators on scalar values."""

    @abstractmethod
    def lower(self, op: str, a: Expr, b: Expr) -> Expr:
        """Lower ``a op b``.

        :param op: symbol of the operator in Python.
        :param a: left operand.
        :param b: right operand.
        :return: the result.
        :raises TranslationError: for a bitwise operator on floats.
        """


class BinaryLowering(BinaryOperators):
    """Binary operators lowered to C, in the dialect of the function.

    :param ctx: context of the function.
    """

    def __init__(self, ctx: FunctionContext):
        """Keep the context."""
        self.ctx = ctx

    def lower(self, op: str, a: Expr, b: Expr) -> Expr:
        """Compute constants directly; ``&``, ``|`` and ``^`` keep the type of two booleans."""
        ty, weak = T.unify((a.ty, a.weak), (b.ty, b.weak), self.ctx.default_float)
        operation = TypedOperation(op, a, b, T.INT32 if ty.is_bool else ty, weak)
        folded = self._fold(operation)
        if folded is not None:
            return folded
        if op in BITWISE and ty.is_bool:
            return CExpression(f"({a.code} {op} {b.code})", T.BOOL, weak)
        return self._LOWERINGS.get(op, BinaryLowering._bitwise)(self, operation)

    def _fold(self, operation: BinaryOperation) -> Optional[Expr]:
        """Compute an operation between constants (essential for the sizes of shared arrays).

        :param operation: the operation.
        :return: constant result, ``None`` if it must be computed by the kernel.
        """
        a, b, op, ty = operation.a, operation.b, operation.op, operation.ty
        if not (a.is_const and b.is_const) or op not in _FOLDABLE:
            return None
        try:
            value = _FOLDABLE[op](a.const, b.const)
        except (ZeroDivisionError, TypeError, ValueError):
            return None
        value = python_value(value, ty)
        return CExpression(self.ctx.dialect.literal(value, ty), ty, operation.weak, const=value)

    def _coerced(self, operation: BinaryOperation) -> Tuple[str, str]:
        """Convert both operands to the type of the result.

        :param operation: the operation.
        :return: C code of each operand.
        """
        return (self.ctx.coerce(operation.a, operation.ty),
                self.ctx.coerce(operation.b, operation.ty))

    def _simple(self, operation: BinaryOperation) -> Expr:
        """Lower an operator that is the same in C.

        :param operation: the operation.
        :return: the result.
        """
        ca, cb = self._coerced(operation)
        return operation.result(f"({ca} {operation.op} {cb})")

    def _true_division(self, operation: BinaryOperation) -> Expr:
        """Lower ``/``, which divides integers as floats.

        :param operation: the operation.
        :return: the result, a float.
        """
        ty = operation.ty if operation.ty.is_float else self.ctx.default_float
        return self._simple(TypedOperation("/", operation.a, operation.b, ty, operation.weak))

    def _division(self, operation: BinaryOperation) -> Expr:
        """Lower ``//`` and ``%``; on unsigned integers, they are the same as in C.

        :param operation: the operation.
        :return: the result.
        """
        if operation.ty.is_unsigned:
            ca, cb = self._coerced(operation)
            return operation.result(f"({ca} {'/' if operation.op == '//' else '%'} {cb})")
        if operation.ty.is_float:
            return self._float_division(operation)
        return self._signed_division(operation)

    def _float_division(self, operation: BinaryOperation) -> Expr:
        """Lower ``//`` and ``%`` on floats, with ``floor`` or a helper function.

        :param operation: the operation.
        :return: the result.
        """
        ca, cb = self._coerced(operation)
        if operation.op == "//":
            return operation.result(f"floor({ca} / {cb})")
        return operation.result(f"{self._helper('_ug_mod', operation.ty, _FLOAT_MOD)}({ca}, {cb})")

    def _signed_division(self, operation: BinaryOperation) -> Expr:
        """Lower ``//`` and ``%`` on signed integers, with a helper function unless the divisor is a
        constant power of two.

        :param operation: the operation.
        :return: the result.
        """
        ca, cb = self._coerced(operation)
        floor, divisor = operation.op == "//", operation.b.const
        shift = _power_of_two_exponent(divisor)
        if shift is not None:  # power-of-2 divisor: shift/mask, exact even for a < 0
            return operation.result(f"({ca} >> {shift})" if floor else f"({ca} & {divisor - 1})")
        helper = (self._helper("_ug_floordiv", operation.ty, _FLOORDIV) if floor
                  else self._helper("_ug_mod", operation.ty, _INTEGER_MOD))
        return operation.result(f"{helper}({ca}, {cb})")

    def _power(self, operation: BinaryOperation) -> Expr:
        """Lower ``**``: the square of a float variable is a product, integers use a helper
        function, and the other floats use ``pow``.

        :param operation: the operation.
        :return: the result.
        """
        a, b = operation.a, operation.b
        if operation.ty.is_float and b.const == 2 and not a.is_const and a.code.isidentifier():
            return operation.result(f"({a.code} * {a.code})")
        ca, cb = self._coerced(operation)
        if operation.ty.is_float:
            return operation.result(f"pow({ca}, {cb})")
        return operation.result(f"{self._helper('_ug_ipow', operation.ty, _IPOW)}({ca}, {cb})")

    def _bitwise(self, operation: BinaryOperation) -> Expr:
        """Lower a bitwise operator or a shift, whose right operand keeps its own type.

        :param operation: the operation.
        :return: the result.
        :raises TranslationError: for floats.
        """
        if not operation.ty.is_int:
            raise self.ctx.error(f"operator {operation.op} only applies to integers")
        left = self.ctx.coerce(operation.a, operation.ty)
        right = operation.b.code if operation.op in SHIFTS else \
            self.ctx.coerce(operation.b, operation.ty)
        return operation.result(f"({left} {operation.op} {right})")

    def _helper(self, prefix: str, ty: T.ScalarType, template: str) -> str:
        """Add to the program the helper function of an operation, for a type.

        :param prefix: start of its name.
        :param ty: type of its parameters and of its result.
        :param template: its code, where ``{cty}`` stands for the type.
        :return: its name.
        """
        cty = self.ctx.dialect.ctype(ty)
        return self.ctx.require_helper(f"{prefix}_{cty}", template.format(cty=cty))

    _LOWERINGS: ClassVar[Dict[str, Callable[[BinaryLowering, BinaryOperation], Expr]]] = {}


BinaryLowering._LOWERINGS = {
    **dict.fromkeys(ARITHMETIC, BinaryLowering._simple),
    "/": BinaryLowering._true_division,
    "//": BinaryLowering._division,
    "%": BinaryLowering._division,
    "**": BinaryLowering._power,
}
