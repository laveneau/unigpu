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
        """Read the integer.

        :return: its value for the current thread.
        """


class DeferredConversions(numbers.Integral):
    """Conversions, comparisons and NumPy operations of the integer that ``int()`` reads.

    It has no hash: its value changes from one thread to the other.
    """

    __hash__: ClassVar[None] = None  # type: ignore[assignment]  # as in numbers.Complex

    def __index__(self) -> int:
        """Read the integer to use it as an index.

        :return: its current value.
        """
        return int(self)

    def __float__(self) -> float:
        """Read the integer as a floating-point number.

        :return: its current value.
        """
        return float(int(self))

    def __str__(self) -> str:
        """Show the current value, not the name.

        :return: the integer, as text.
        """
        return str(int(self))

    def __format__(self, spec: str) -> str:
        """Format the current value, as in an f-string.

        :param spec: format of an integer (``"03d"``...).
        :return: the formatted text.
        """
        return format(int(self), spec)

    def __trunc__(self) -> int:
        """Truncate the integer, which changes nothing.

        :return: its current value.
        """
        return int(self)

    def __floor__(self) -> int:
        """Round the integer down, which changes nothing.

        :return: its current value.
        """
        return math.floor(int(self))

    def __ceil__(self) -> int:
        """Round the integer up, which changes nothing.

        :return: its current value.
        """
        return math.ceil(int(self))

    def __round__(self, ndigits: Any = None) -> int:
        """Round the current value as Python rounds an integer.

        :param ndigits: number of decimals (negative to round to tens, hundreds...).
        :return: the rounded integer.
        """
        return round(int(self), ndigits)

    def __eq__(self, other: Any) -> Any:
        """Compare the current value: ``self == other``.

        :param other: any value.
        :return: result of the comparison.
        """
        return int(self) == other

    def __ne__(self, other: Any) -> Any:
        """Compare the current value: ``self != other``.

        :param other: any value.
        :return: result of the comparison.
        """
        return int(self) != other

    def __lt__(self, other: Any) -> Any:
        """Compare the current value: ``self < other``.

        :param other: any number.
        :return: result of the comparison.
        """
        return int(self) < other

    def __le__(self, other: Any) -> Any:
        """Compare the current value: ``self <= other``.

        :param other: any number.
        :return: result of the comparison.
        """
        return int(self) <= other

    def __gt__(self, other: Any) -> Any:
        """Compare the current value: ``self > other``.

        :param other: any number.
        :return: result of the comparison.
        """
        return int(self) > other

    def __ge__(self, other: Any) -> Any:
        """Compare the current value: ``self >= other``.

        :param other: any number.
        :return: result of the comparison.
        """
        return int(self) >= other

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Run an operation of NumPy (``np.float32(2) * laneid``, ``np.sqrt(laneid)``...) on the
        current values.

        :param ufunc: function of NumPy.
        :param method: name of its method to call (``"__call__"``, ``"reduce"``...).
        :param inputs: arguments, at least one of which is a deferred integer.
        :param kwargs: options of the function.
        :return: result of the operation.
        """
        values = [int(v) if isinstance(v, DeferredConversions) else v for v in inputs]
        return getattr(ufunc, method)(*values, **kwargs)


class DeferredArithmetic(DeferredConversions):
    """Arithmetic of the integer that ``int()`` reads."""

    def __neg__(self) -> int:
        """Negate the current value: ``-self``.

        :return: the resulting integer.
        """
        return -int(self)

    def __pos__(self) -> int:
        """Read the current value: ``+self``.

        :return: the resulting integer.
        """
        return int(self)

    def __abs__(self) -> int:
        """Give the absolute value of the current value: ``abs(self)``.

        :return: the resulting integer.
        """
        return abs(int(self))

    def __invert__(self) -> int:
        """Invert the bits of the current value: ``~self``.

        :return: the resulting integer.
        """
        return ~int(self)

    def __add__(self, other: Any) -> Any:
        """Add: ``self + other``.

        :param other: number added.
        :return: result of the operation.
        """
        return int(self) + other

    def __radd__(self, other: Any) -> Any:
        """Add: ``other + self``.

        :param other: number to which it is added.
        :return: result of the operation.
        """
        return other + int(self)

    def __sub__(self, other: Any) -> Any:
        """Subtract: ``self - other``.

        :param other: number subtracted.
        :return: result of the operation.
        """
        return int(self) - other

    def __rsub__(self, other: Any) -> Any:
        """Subtract: ``other - self``.

        :param other: number from which it is subtracted.
        :return: result of the operation.
        """
        return other - int(self)

    def __mul__(self, other: Any) -> Any:
        """Multiply: ``self * other``.

        :param other: number by which it is multiplied.
        :return: result of the operation.
        """
        return int(self) * other

    def __rmul__(self, other: Any) -> Any:
        """Multiply: ``other * self``.

        :param other: number that it multiplies.
        :return: result of the operation.
        """
        return other * int(self)

    def __floordiv__(self, other: Any) -> Any:
        """Divide, rounded down: ``self // other``.

        :param other: divisor.
        :return: result of the operation.
        """
        return int(self) // other

    def __rfloordiv__(self, other: Any) -> Any:
        """Divide, rounded down: ``other // self``.

        :param other: dividend.
        :return: result of the operation.
        """
        return other // int(self)

    def __truediv__(self, other: Any) -> Any:
        """Divide: ``self / other``.

        :param other: divisor.
        :return: result of the operation.
        """
        return int(self) / other

    def __rtruediv__(self, other: Any) -> Any:
        """Divide: ``other / self``.

        :param other: dividend.
        :return: result of the operation.
        """
        return other / int(self)

    def __mod__(self, other: Any) -> Any:
        """Compute the remainder of a division: ``self % other``.

        :param other: divisor.
        :return: result of the operation.
        """
        return int(self) % other

    def __rmod__(self, other: Any) -> Any:
        """Compute the remainder of a division: ``other % self``.

        :param other: dividend.
        :return: result of the operation.
        """
        return other % int(self)

    def __lshift__(self, other: Any) -> Any:
        """Shift the bits to the left: ``self << other``.

        :param other: number of bits.
        :return: result of the operation.
        """
        return int(self) << other

    def __rlshift__(self, other: Any) -> Any:
        """Shift the bits to the left: ``other << self``.

        :param other: integer to shift.
        :return: result of the operation.
        """
        return other << int(self)

    def __rshift__(self, other: Any) -> Any:
        """Shift the bits to the right: ``self >> other``.

        :param other: number of bits.
        :return: result of the operation.
        """
        return int(self) >> other

    def __rrshift__(self, other: Any) -> Any:
        """Shift the bits to the right: ``other >> self``.

        :param other: integer to shift.
        :return: result of the operation.
        """
        return other >> int(self)

    def __and__(self, other: Any) -> Any:
        """Combine the bits with AND: ``self & other``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return int(self) & other

    def __rand__(self, other: Any) -> Any:
        """Combine the bits with AND: ``other & self``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return other & int(self)

    def __or__(self, other: Any) -> Any:
        """Combine the bits with OR: ``self | other``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return int(self) | other

    def __ror__(self, other: Any) -> Any:
        """Combine the bits with OR: ``other | self``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return other | int(self)

    def __xor__(self, other: Any) -> Any:
        """Combine the bits with XOR: ``self ^ other``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return int(self) ^ other

    def __rxor__(self, other: Any) -> Any:
        """Combine the bits with XOR: ``other ^ self``.

        :param other: the other integer.
        :return: result of the operation.
        """
        return other ^ int(self)

    def __pow__(self, exponent: Any, modulus: Any = None) -> Any:
        """Raise the current value to a power: ``self ** exponent``.

        :param exponent: the power.
        :param modulus: if given, only the remainder of the division by it is kept.
        :return: result of the operation.
        """
        return pow(int(self), exponent, modulus)

    def __rpow__(self, base: Any) -> Any:
        """Raise a number to the power of the current value: ``base ** self``.

        :param base: the number.
        :return: result of the operation.
        """
        return base ** int(self)


class DeferredInteger(DeferredArithmetic):
    """Integer given by ``read`` each time it is used.

    :param name: name of the primitive, to show it without reading it.
    :param read: gives the value for the current thread; its documentation is that of
        the integer.
    """

    def __init__(self, name: str, read: IntegerReader):
        """Take the documentation of ``read``, without reading any value."""
        self._name = name
        self._read = read
        self.__doc__ = read.__doc__

    def __repr__(self) -> str:
        """Show the name of the primitive, without reading it.

        :return: for example ``"unigpu.laneid"``.
        """
        return f"unigpu.{self._name}"

    def __int__(self) -> int:
        """Read the integer: every other operation goes through this one.

        :return: its value for the current thread.
        """
        return self._read()
