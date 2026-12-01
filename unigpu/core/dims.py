"""Dimension triples (x, y, z) used for grids and blocks."""

from __future__ import annotations

from abc import abstractmethod
from typing import Sequence, Tuple, Union

import numpy as np

from ..errors import LaunchError

DimLike = Union[int, Sequence[int]]

#: Maximum number of dimensions of a grid or a block.
MAX_DIMS = 3


class Dim3(Sequence[int]):
    """Triple ``(x, y, z)``; missing dimensions are 1."""

    @property
    @abstractmethod
    def x(self) -> int:
        """Extent along the first axis."""

    @property
    @abstractmethod
    def y(self) -> int:
        """Extent along the second axis."""

    @property
    @abstractmethod
    def z(self) -> int:
        """Extent along the third axis."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Product ``x * y * z`` (total number of elements)."""


class Extent3(Tuple[int, int, int], Dim3):
    """Triple stored as a tuple: compared, unpacked and hashed as one.

    :param x: extent along the first axis.
    :param y: extent along the second axis.
    :param z: extent along the third axis.
    """

    __slots__ = ()

    def __new__(cls, x: int = 1, y: int = 1, z: int = 1) -> Extent3:
        """Create the tuple from three separate extents."""
        return super().__new__(cls, (x, y, z))

    @property
    def x(self) -> int:
        """First item of the tuple."""
        return self[0]

    @property
    def y(self) -> int:
        """Second item of the tuple."""
        return self[1]

    @property
    def z(self) -> int:
        """Third item of the tuple."""
        return self[2]

    @property
    def size(self) -> int:
        """Product of the three items."""
        return self[0] * self[1] * self[2]


def normalize_dim(value: DimLike, what: str) -> Dim3:
    """Convert an integer or a tuple of 1 to 3 strictly positive integers to :class:`Dim3`.

    :param value: value given by the user (``256``, ``(16, 16)``...).
    :param what: name of the quantity, used in the error message.
    :return: the triple, whose missing dimensions are 1.
    :raises LaunchError: if the value is malformed.
    """
    dims = _integers(value, what)
    if not 1 <= len(dims) <= MAX_DIMS:
        raise LaunchError(f"{what} must have 1 to {MAX_DIMS} dimensions: {dims}")
    if any(d <= 0 for d in dims):
        raise LaunchError(f"{what} must be strictly positive: {dims}")
    return Extent3(*dims)


def _integers(value: DimLike, what: str) -> Tuple[int, ...]:
    """Convert a size to a tuple, whatever its length.

    :param value: value given by the user.
    :param what: name of the quantity, used in the error message.
    :return: the integer or the integers of ``value``.
    :raises LaunchError: if the value is neither an integer nor a sequence of integers.
    """
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    if isinstance(value, (str, bytes)):
        raise LaunchError(f"{what} must be an integer or a tuple of integers: {value!r}")
    try:
        return tuple(int(v) for v in value)
    except (TypeError, ValueError):
        raise LaunchError(f"{what} must be an integer or a tuple of integers") from None
