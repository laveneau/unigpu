"""Dimension triples (x, y, z) used for grids and blocks."""

from __future__ import annotations

from typing import NamedTuple, Sequence, Union

import numpy as np

from ..errors import LaunchError

DimLike = Union[int, Sequence[int]]

#: Maximum number of dimensions of a grid or a block.
MAX_DIMS = 3


class Dim3(NamedTuple):
    """Triple ``(x, y, z)``; missing dimensions are 1."""

    x: int = 1
    y: int = 1
    z: int = 1

    @property
    def size(self) -> int:
        """Product ``x * y * z`` (total number of elements)."""
        return self.x * self.y * self.z


def normalize_dim(value: DimLike, what: str) -> Dim3:
    """Convert an integer or a tuple of 1 to 3 strictly positive integers to :class:`Dim3`.

    :param value: value given by the user (``256``, ``(16, 16)``...).
    :param what: name of the quantity, used in the error message.
    :raises LaunchError: if the value is malformed.
    """
    if isinstance(value, (int, np.integer)):
        value = (int(value),)
    if isinstance(value, (str, bytes)):
        raise LaunchError(f"{what} must be an integer or a tuple of integers: {value!r}")
    try:
        dims = tuple(int(v) for v in value)
    except (TypeError, ValueError):
        raise LaunchError(f"{what} must be an integer or a tuple of integers") from None
    if not 1 <= len(dims) <= MAX_DIMS:
        raise LaunchError(f"{what} must have 1 to {MAX_DIMS} dimensions: {dims}")
    if any(d <= 0 for d in dims):
        raise LaunchError(f"{what} must be strictly positive: {dims}")
    return Dim3(*dims)
