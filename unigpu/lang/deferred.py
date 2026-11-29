"""Integers read when they are used, not when they are named.

In numba-cuda, ``cuda.laneid`` is an integer, not a function: its value
depends on the thread that reads it. :class:`DeferredInteger` behaves like this
integer in Python (indices, operations, NumPy) and reads its value at each use.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, ClassVar, Protocol


class IntegerReader(Protocol):
    """Reads the current value of an integer."""

    def __call__(self) -> int:
        """Value for the current thread."""


class DeferredConversions(numbers.Integral):
    """Conversions, comparisons and NumPy operations of the integer that ``int()`` reads.

    It has no hash: its value changes from one thread to the other.
    """

    __hash__: ClassVar[None] = None  # type: ignore[assignment]  # as in numbers.Complex

    def __index__(self) -> int:
        return int(self)

    def __float__(self) -> float:
        return float(int(self))

    def __str__(self) -> str:
        return str(int(self))

    def __format__(self, spec: str) -> str:
        return format(int(self), spec)

    def __trunc__(self) -> int:
        return int(self)

    def __floor__(self) -> int:
        return math.floor(int(self))

    def __ceil__(self) -> int:
        return math.ceil(int(self))

    def __round__(self, ndigits: Any = None) -> int:
        return round(int(self), ndigits)

    def __eq__(self, other: Any) -> Any:
        return int(self) == other

    def __ne__(self, other: Any) -> Any:
        return int(self) != other

    def __lt__(self, other: Any) -> Any:
        return int(self) < other

    def __le__(self, other: Any) -> Any:
        return int(self) <= other

    def __gt__(self, other: Any) -> Any:
        return int(self) > other

    def __ge__(self, other: Any) -> Any:
        return int(self) >= other

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Operation of NumPy (``np.float32(2) * laneid``, ``np.sqrt(laneid)``...)."""
        values = [int(v) if isinstance(v, DeferredConversions) else v for v in inputs]
        return getattr(ufunc, method)(*values, **kwargs)


class DeferredArithmetic(DeferredConversions):
    """Arithmetic of the integer that ``int()`` reads."""

    def __neg__(self) -> int:
        return -int(self)

    def __pos__(self) -> int:
        return int(self)

    def __abs__(self) -> int:
        return abs(int(self))

    def __invert__(self) -> int:
        return ~int(self)

    def __add__(self, other: Any) -> Any:
        return int(self) + other

    def __radd__(self, other: Any) -> Any:
        return other + int(self)

    def __sub__(self, other: Any) -> Any:
        return int(self) - other

    def __rsub__(self, other: Any) -> Any:
        return other - int(self)

    def __mul__(self, other: Any) -> Any:
        return int(self) * other

    def __rmul__(self, other: Any) -> Any:
        return other * int(self)

    def __floordiv__(self, other: Any) -> Any:
        return int(self) // other

    def __rfloordiv__(self, other: Any) -> Any:
        return other // int(self)

    def __truediv__(self, other: Any) -> Any:
        return int(self) / other

    def __rtruediv__(self, other: Any) -> Any:
        return other / int(self)

    def __mod__(self, other: Any) -> Any:
        return int(self) % other

    def __rmod__(self, other: Any) -> Any:
        return other % int(self)

    def __lshift__(self, other: Any) -> Any:
        return int(self) << other

    def __rlshift__(self, other: Any) -> Any:
        return other << int(self)

    def __rshift__(self, other: Any) -> Any:
        return int(self) >> other

    def __rrshift__(self, other: Any) -> Any:
        return other >> int(self)

    def __and__(self, other: Any) -> Any:
        return int(self) & other

    def __rand__(self, other: Any) -> Any:
        return other & int(self)

    def __or__(self, other: Any) -> Any:
        return int(self) | other

    def __ror__(self, other: Any) -> Any:
        return other | int(self)

    def __xor__(self, other: Any) -> Any:
        return int(self) ^ other

    def __rxor__(self, other: Any) -> Any:
        return other ^ int(self)

    def __pow__(self, exponent: Any, modulus: Any = None) -> Any:
        return pow(int(self), exponent, modulus)

    def __rpow__(self, base: Any) -> Any:
        return base ** int(self)


class DeferredInteger(DeferredArithmetic):
    """Integer given by ``read`` each time it is used.

    :param name: name of the primitive, to show it without reading it.
    :param read: gives the value for the current thread; its documentation is that of
        the integer.
    """

    def __init__(self, name: str, read: IntegerReader):
        self._name = name
        self._read = read
        self.__doc__ = read.__doc__

    def __repr__(self) -> str:
        return f"unigpu.{self._name}"

    def __int__(self) -> int:
        return self._read()
