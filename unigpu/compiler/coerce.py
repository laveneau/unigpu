"""Conversion of a value to a scalar type, in the generated C code."""

from __future__ import annotations

from .dialects.base import Dialect
from .types import ScalarType
from .values import Expr


def python_value(value, ty: ScalarType):
    """Convert a Python constant to a type.

    :param value: the constant.
    :param ty: type of the result.
    :return: a ``bool``, a ``float``, or an ``int`` (without the fractional part of a float).
    """
    if ty.is_bool:
        return bool(value)
    if ty.is_float:
        return float(value)
    return int(value)


def coerce(expr: Expr, ty: ScalarType, dialect: Dialect) -> str:
    """Convert an expression to a type.

    A constant is rewritten directly in the right type (``2`` becomes ``2.0f``) rather than
    converted: the generated code stays readable.

    :param expr: expression to convert.
    :param ty: type of the result.
    :param dialect: language of the program.
    :return: C code of the converted expression.
    """
    if expr.is_const:
        return dialect.literal(python_value(expr.const, ty), ty)
    if expr.ty == ty:
        return expr.code
    return dialect.cast(expr.code, ty)
