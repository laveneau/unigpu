"""Types of a launch's arguments (equivalent of ``numba.typeof``)."""

from __future__ import annotations

from typing import Any, Union

import numpy as np

from ..errors import UnigpuError
from . import types as T

ArgType = Union[T.ScalarType, T.ArrayType]


def is_array_like(value: Any) -> bool:
    """Recognize NumPy arrays and device arrays (duck typing).

    :param value: argument of a launch.
    :return: true for an array, false for a scalar, even a NumPy one.
    """
    return (not isinstance(value, np.generic) and hasattr(value, "shape")
            and hasattr(value, "dtype") and hasattr(value, "ndim"))


def typeof(value: Any, default_float: T.ScalarType) -> ArgType:
    """Find the type of a kernel argument.

    As in numba: a Python integer is an ``int64`` and a Python float a ``float64``, unless the
    device does not support double precision (``default_float`` is then ``float32``).

    :param value: argument of the launch.
    :param default_float: type of a Python float.
    :return: type of the argument; an array is in global memory.
    :raises UnigpuError: for an unsupported argument type.
    """
    if is_array_like(value):
        return _array_type(value)
    return _scalar_type(value, default_float)


def _array_type(array: Any) -> T.ArrayType:
    """Find the type of an array argument.

    :param array: NumPy or device array.
    :return: its type, in global memory.
    :raises UnigpuError: for a 0-dimensional array, or elements of an unsupported type.
    """
    if array.ndim == 0:
        raise UnigpuError("0-dimensional arrays are not supported")
    return T.ContiguousArrayType(T.storage_type(T.scalar_from_dtype(array.dtype)), array.ndim)


def _scalar_type(value: Any, default_float: T.ScalarType) -> T.ScalarType:
    """Find the type of a scalar argument.

    :param value: Python or NumPy scalar.
    :param default_float: type of a Python float.
    :return: its type.
    :raises UnigpuError: for an unsupported argument type.
    """
    if isinstance(value, (bool, np.bool_)):
        return T.BOOL
    if isinstance(value, int):
        return T.INT64
    if isinstance(value, float):
        return default_float
    if isinstance(value, np.generic):
        return T.scalar_from_dtype(value.dtype)
    raise UnigpuError(f"unsupported argument type: {type(value).__name__} "
                      "(NumPy arrays, device arrays or scalars)")
