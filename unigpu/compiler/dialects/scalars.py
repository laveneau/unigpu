"""C names of the scalar types."""

from __future__ import annotations

from typing import Mapping

from .. import types as T

#: C name of each scalar type, by its name.
C_TYPES: Mapping[str, str] = {
    "bool": "bool", "int8": "char", "int16": "short", "int32": "int", "int64": "long",
    "uint8": "uchar", "uint16": "ushort", "uint32": "uint", "uint64": "ulong",
    "float16": "half", "float32": "float", "float64": "double",
}


def c_name(ty: T.ScalarType) -> str:
    """C name of ``ty`` (whether the device supports it or not)."""
    return C_TYPES[ty.name]
