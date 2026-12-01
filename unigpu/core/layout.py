"""Shape and type of the elements of an array whose elements are contiguous."""

from __future__ import annotations

import itertools
import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np


class ArrayLayout(ABC):
    """Shape and type of the elements of a contiguous array (the properties of NumPy)."""

    shape: Tuple[int, ...]
    dtype: np.dtype

    @property
    @abstractmethod
    def ndim(self) -> int:
        """Number of dimensions."""

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of elements."""

    @property
    @abstractmethod
    def itemsize(self) -> int:
        """Size of an element, in bytes."""

    @property
    @abstractmethod
    def nbytes(self) -> int:
        """Size of the elements, in bytes."""

    @property
    @abstractmethod
    def strides(self) -> Tuple[int, ...]:
        """Bytes between two consecutive elements of each dimension."""

    @abstractmethod
    def reshaped(self, shape: Any) -> ArrayLayout:
        """Give another shape to the same elements.

        :param shape: an integer or a tuple; a ``-1`` dimension is inferred.
        :return: the new layout (this one does not change).
        :raises ValueError: if the number of elements differs.
        """

    @abstractmethod
    def viewed_as(self, dtype: Any) -> ArrayLayout:
        """Give another type to the same bytes (the last dimension adapts).

        :param dtype: any NumPy type.
        :return: the new layout (this one does not change).
        :raises ValueError: if the last dimension does not hold whole elements.
        """


@dataclass(frozen=True)
class CLayout(ArrayLayout):
    """Layout in C order: the last dimension is contiguous."""

    shape: Tuple[int, ...]
    dtype: np.dtype

    @classmethod
    def create(cls, shape: Any, dtype: Any) -> CLayout:
        """Build a layout from the values given by the user.

        :param shape: an integer or a tuple of integers.
        :param dtype: any NumPy type.
        :return: the normalized layout.
        :raises ValueError: for a negative dimension.
        """
        layout = cls(_as_shape(shape), np.dtype(dtype))
        if any(extent < 0 for extent in layout.shape):
            raise ValueError(f"negative dimensions: {layout.shape}")
        return layout

    @property
    def ndim(self) -> int:
        """Length of the shape."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Product of the dimensions (1 without any dimension), in 64 bits."""
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def itemsize(self) -> int:
        """Size given by the NumPy type, in bytes."""
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        """Number of elements times the size of one, in bytes."""
        return self.size * self.itemsize

    @property
    def strides(self) -> Tuple[int, ...]:
        """Products of the size of an element and of the dimensions that follow each one."""
        if not self.shape:
            return ()
        steps = itertools.accumulate(reversed(self.shape[1:]), operator.mul,
                                     initial=self.itemsize)
        return tuple(reversed(list(steps)))

    def reshaped(self, shape: Any) -> ArrayLayout:
        """Keep the type; the new shape must hold exactly the same number of elements."""
        return CLayout(_resolved(_as_shape(shape), self.size), self.dtype)

    def viewed_as(self, dtype: Any) -> ArrayLayout:
        """Change the last dimension only; an array without any dimension gets one."""
        dtype = np.dtype(dtype)
        last = self.shape[-1] * self.itemsize if self.shape else self.itemsize
        if last % dtype.itemsize:
            raise ValueError("the last dimension is not compatible with this type")
        return CLayout((*self.shape[:-1], last // dtype.itemsize), dtype)


def _as_shape(shape: Any) -> Tuple[int, ...]:
    """Convert a shape given by the user to a tuple.

    :param shape: an integer or a sequence of integers.
    :return: the dimensions, as Python integers.
    """
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _resolved(shape: Tuple[int, ...], size: int) -> Tuple[int, ...]:
    """Replace the possible ``-1`` dimension of a shape.

    :param shape: dimensions, at most one of which is ``-1``.
    :param size: number of elements to hold.
    :return: the shape, holding exactly ``size`` elements.
    :raises ValueError: if no such shape exists, or if several dimensions are ``-1``.
    """
    unknown = [axis for axis, extent in enumerate(shape) if extent == -1]
    if len(unknown) > 1:
        raise ValueError("only one dimension can be -1")
    if unknown:
        shape = _inferred(shape, unknown[0], size)
    if int(np.prod(shape, dtype=np.int64)) != size:
        raise ValueError(f"cannot reshape {size} elements into shape {shape}")
    return shape


def _inferred(shape: Tuple[int, ...], axis: int, size: int) -> Tuple[int, ...]:
    """Compute the dimension that holds the rest of the elements.

    :param shape: dimensions, only one of which is ``-1``.
    :param axis: rank of this dimension.
    :param size: number of elements to hold.
    :return: the shape with this dimension replaced.
    :raises ValueError: if the other dimensions do not divide ``size``.
    """
    known = int(np.prod([e for e in shape if e != -1], dtype=np.int64))
    if known == 0 or size % known:
        raise ValueError(f"cannot reshape {size} elements into shape {shape}")
    return (*shape[:axis], size // known, *shape[axis + 1:])
