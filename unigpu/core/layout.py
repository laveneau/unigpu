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
        """Same elements, another shape (a ``-1`` dimension is inferred).

        :raises ValueError: if the number of elements differs.
        """

    @abstractmethod
    def viewed_as(self, dtype: Any) -> ArrayLayout:
        """Same bytes, another type of element (the last dimension adapts).

        :raises ValueError: if the last dimension does not hold whole elements.
        """


@dataclass(frozen=True)
class CLayout(ArrayLayout):
    """Layout in C order: the last dimension is contiguous."""

    shape: Tuple[int, ...]
    dtype: np.dtype

    @classmethod
    def create(cls, shape: Any, dtype: Any) -> CLayout:
        """Layout of ``shape`` (an integer or a tuple) and ``dtype`` (any NumPy type).

        :raises ValueError: for a negative dimension.
        """
        layout = cls(_as_shape(shape), np.dtype(dtype))
        if any(extent < 0 for extent in layout.shape):
            raise ValueError(f"negative dimensions: {layout.shape}")
        return layout

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def itemsize(self) -> int:
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        return self.size * self.itemsize

    @property
    def strides(self) -> Tuple[int, ...]:
        if not self.shape:
            return ()
        steps = itertools.accumulate(reversed(self.shape[1:]), operator.mul,
                                     initial=self.itemsize)
        return tuple(reversed(list(steps)))

    def reshaped(self, shape: Any) -> ArrayLayout:
        return CLayout(_resolved(_as_shape(shape), self.size), self.dtype)

    def viewed_as(self, dtype: Any) -> ArrayLayout:
        dtype = np.dtype(dtype)
        last = self.shape[-1] * self.itemsize if self.shape else self.itemsize
        if last % dtype.itemsize:
            raise ValueError("the last dimension is not compatible with this type")
        return CLayout((*self.shape[:-1], last // dtype.itemsize), dtype)


def _as_shape(shape: Any) -> Tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _resolved(shape: Tuple[int, ...], size: int) -> Tuple[int, ...]:
    """``shape``, its possible ``-1`` dimension replaced, holding ``size`` elements."""
    unknown = [axis for axis, extent in enumerate(shape) if extent == -1]
    if len(unknown) > 1:
        raise ValueError("only one dimension can be -1")
    if unknown:
        shape = _inferred(shape, unknown[0], size)
    if int(np.prod(shape, dtype=np.int64)) != size:
        raise ValueError(f"cannot reshape {size} elements into shape {shape}")
    return shape


def _inferred(shape: Tuple[int, ...], axis: int, size: int) -> Tuple[int, ...]:
    """``shape`` whose dimension ``axis`` (``-1``) holds the rest of ``size`` elements."""
    known = int(np.prod([e for e in shape if e != -1], dtype=np.int64))
    if known == 0 or size % known:
        raise ValueError(f"cannot reshape {size} elements into shape {shape}")
    return (*shape[:axis], size // known, *shape[axis + 1:])
