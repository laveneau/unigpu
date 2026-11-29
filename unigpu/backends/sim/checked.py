"""Arrays with checked accesses for the simulator.

On a real GPU, an out-of-bounds index silently corrupts memory, and a
negative index does not mean what it means in Python. The simulator refuses
both with an explicit ``IndexError``.
"""

from __future__ import annotations

import numbers
import sys
from abc import ABC, abstractmethod
from typing import Any, Tuple

import numpy as np


def _called_by_numpy() -> bool:
    """True if the access comes from NumPy itself (printing, comparison...), not from the kernel."""
    caller = sys._getframe(2)
    return caller.f_globals.get("__name__", "").startswith("numpy")


def _is_integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


class CheckedArray(ABC):
    """Array whose every element access by a kernel is checked (no slices, bounds checked).

    Only the accesses written in kernels are checked: NumPy keeps free access
    (``print(array)`` remains possible to debug).
    """

    @abstractmethod
    def __getitem__(self, index: Any) -> Any:
        """Element at ``index``.

        :raises IndexError: for a slice or an index out of bounds.
        """

    @abstractmethod
    def __setitem__(self, index: Any, value: Any) -> None:
        """Assign the element at ``index``.

        :raises IndexError: for a slice or an index out of bounds.
        """


class BoundsCheckedArray(np.ndarray, CheckedArray):
    """NumPy view that checks the indices before reading or writing."""

    def _validate(self, index: Any) -> Tuple[int, ...]:
        indices = index if isinstance(index, tuple) else (index,)
        if len(indices) != self.ndim or not all(_is_integer(i) for i in indices):
            raise IndexError(f"invalid access {index!r}: a kernel accesses an element with "
                             f"exactly {self.ndim} integer index(es) (no slices)")
        for axis, (position, extent) in enumerate(zip(indices, self.shape)):
            if not 0 <= position < extent:
                raise IndexError(f"index {int(position)} out of bounds for axis {axis} "
                                 f"(size {extent})")
        return indices

    def __getitem__(self, index: Any) -> Any:
        plain = self.view(np.ndarray)
        if _called_by_numpy():
            return plain[index]
        return plain[self._validate(index)]

    def __setitem__(self, index: Any, value: Any) -> None:
        plain = self.view(np.ndarray)
        if _called_by_numpy():
            plain[index] = value
        else:
            plain[self._validate(index)] = value


def checked(array: np.ndarray) -> BoundsCheckedArray:
    """Checked view of ``array`` (same data, no copy)."""
    return array.view(BoundsCheckedArray)
