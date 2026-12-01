"""C names and literals of the scalar types."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .. import types as T

#: C name of each scalar type, by its name.
C_TYPES: Mapping[str, str] = {
    "bool": "bool", "int8": "char", "int16": "short", "int32": "int", "int64": "long",
    "uint8": "uchar", "uint16": "ushort", "uint32": "uint", "uint64": "ulong",
    "float16": "half", "float32": "float", "float64": "double",
}


def c_name(ty: T.ScalarType) -> str:
    """Find the C name of a scalar type.

    :param ty: the type, whether the device supports it or not.
    :return: its C name.
    """
    return C_TYPES[ty.name]


def c_literal(value: Any, ty: T.ScalarType) -> str:
    """Write a literal.

    :param value: Python value.
    :param ty: type of the literal.
    :return: C code; a negative number is between parentheses.
    """
    if ty.is_bool:
        return "true" if value else "false"
    if ty.is_float:
        return _float_literal(float(value), ty)
    return _int_literal(int(value), ty)


def _float_literal(value: float, ty: T.ScalarType) -> str:
    """Write a float.

    :param value: Python value, which can be infinite or not a number.
    :param ty: type of the literal.
    :return: C code, with the suffix or the conversion that its type needs.
    """
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "(-INFINITY)"
    text = repr(value)  # always contains "." or "e" (e.g. 2.0, 1e-10)
    if ty == T.FLOAT32:
        text += "f"
    elif ty == T.FLOAT16:
        text = f"((half){text}f)"
    return f"({text})" if value < 0 else text


def _int_literal(value: int, ty: T.ScalarType) -> str:
    """Write an integer.

    :param value: Python value.
    :param ty: type of the literal.
    :return: C code, with the suffix or the conversion that its type needs.
    """
    if ty.is_unsigned:
        text = f"{value}u" if ty.bits <= 32 else f"{value}ul"
    elif ty.bits == 64:
        text = f"{value}L"
    else:
        text = str(value)
    if ty.bits < 32:
        text = f"(({c_name(ty)}){text})"
    return f"({text})" if value < 0 else text
