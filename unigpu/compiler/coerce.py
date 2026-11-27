"""Conversion of a value to a scalar type, in the generated C code."""

from __future__ import annotations

from .dialects.base import Dialect
from .types import ScalarType
from .values import Expr


def python_value(value, ty: ScalarType):
    """Convert a Python constant to the type ``ty`` (bool, int or float)."""
    if ty.is_bool:
        return bool(value)
    if ty.is_float:
        return float(value)
    return int(value)


def coerce(expr: Expr, ty: ScalarType, dialect: Dialect) -> str:
    """C code of ``expr`` converted to the type ``ty``.

    A constant is rewritten directly in the right type (``2`` becomes
    ``2.0f``) rather than converted: the generated code stays readable.
    """
    if expr.is_const:
        return dialect.literal(python_value(expr.const, ty), ty)
    if expr.ty == ty:
        return expr.code
    return dialect.cast(expr.code, ty)
