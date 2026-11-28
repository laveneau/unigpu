"""Python operators translated to C, with Python's semantics (the binary ones in
:mod:`.arithmetic`)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from . import types as T
from .arithmetic import BinaryOperators
from .coerce import python_value
from .context import FunctionContext
from .values import CExpression, Expr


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
    """Operators lowered to C, in the dialect of the function.

    :param binary: the binary operators.
    """

    def __init__(self, ctx: FunctionContext, binary: BinaryOperators):
        self.ctx = ctx
        self.dialect = ctx.dialect
        self._binary = binary

    def binary(self, op: str, a: Expr, b: Expr) -> Expr:
        return self._binary.lower(op, a, b)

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

