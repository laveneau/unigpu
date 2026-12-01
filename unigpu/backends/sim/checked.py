"""Arrays with checked accesses for the simulator.

On a real GPU, an out-of-bounds index silently corrupts memory, and a
negative index does not mean what it means in Python. The simulator refuses
both with an explicit ``IndexError``.

The arrays also tell when a write changes a value: the memory then gets a new
number, which tells whether it has changed between two moments of a launch.
"""

from __future__ import annotations

import itertools
import numbers
import sys
from abc import ABC, abstractmethod
from typing import Any, Tuple

import numpy as np


def _called_by_numpy() -> bool:
    """Tell who accesses the array: NumPy itself (printing, comparison...) or the kernel.

    :return: true if the caller of the calling method belongs to NumPy.
    """
    caller = sys._getframe(2)
    return caller.f_globals.get("__name__", "").startswith("numpy")


def _is_integer(value: Any) -> bool:
    """Tell whether a value can be an index.

    :param value: value of any type.
    :return: true for the integers of Python and NumPy, false for the booleans.
    """
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


class MemoryState(ABC):
    """State of the memory that the threads of a launch read and write."""

    @property
    @abstractmethod
    def version(self) -> int:
        """Number of the current state: the same number means that nothing has changed."""

    @abstractmethod
    def changed(self) -> None:
        """A value has changed: the memory is in a new state."""


class NumberedMemory(MemoryState):
    """Number the states of the memory, never giving the same number twice."""

    def __init__(self) -> None:
        """Number the first state."""
        self._numbers = itertools.count()
        self.changed()

    @property
    def version(self) -> int:
        """Last number given."""
        return self._version

    def changed(self) -> None:
        """Take the next number, even if the memory is back to an older state."""
        self._version = next(self._numbers)


class CheckedArray(ABC):
    """Array whose every element access by a kernel is checked (no slices, bounds checked).

    Only the accesses written in kernels are checked: NumPy keeps free access
    (``print(array)`` remains possible to debug).
    """

    @abstractmethod
    def __getitem__(self, index: Any) -> Any:
        """Read an element.

        :param index: an integer, or a tuple of one integer per dimension.
        :return: the element.
        :raises IndexError: for a slice or an index out of bounds.
        """

    @abstractmethod
    def __setitem__(self, index: Any, value: Any) -> None:
        """Assign an element.

        :param index: an integer, or a tuple of one integer per dimension.
        :param value: new value of the element.
        :raises IndexError: for a slice or an index out of bounds.
        """


class BoundsCheckedArray(np.ndarray, CheckedArray):
    """NumPy view that checks the indices before reading or writing, and tells the changes."""

    #: told when a value changes (a view of a checked array changes the same memory).
    memory: MemoryState = NumberedMemory()

    def __array_finalize__(self, source: Any) -> None:
        """Give the memory of the source to its new view (NumPy calls this for each new array).

        :param source: array that the new one comes from, if there is one.
        """
        self.memory = getattr(source, "memory", self.memory)

    def _validate(self, index: Any) -> Tuple[int, ...]:
        """Check the indices of an access written in a kernel.

        :param index: what the kernel writes between square brackets.
        :return: one index per dimension.
        :raises IndexError: for a slice, a missing index or an index out of bounds.
        """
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
        """Check the index, unless NumPy itself reads the array."""
        plain = self.view(np.ndarray)
        if _called_by_numpy():
            return plain[index]
        return plain[self._validate(index)]

    def __setitem__(self, index: Any, value: Any) -> None:
        """Check the index, unless NumPy itself writes the array: the memory is then supposed to
        change, without any comparison."""
        if _called_by_numpy():
            self.view(np.ndarray)[index] = value
            self.memory.changed()
        else:
            self._write(self._validate(index), value)

    def _write(self, indices: Tuple[int, ...], value: Any) -> None:
        """Assign an element, and tell the memory if its bytes change. Unlike the values, the bytes
        tell 0.0 from -0.0, and compare NaN.

        :param indices: one valid index per dimension.
        :param value: new value of the element.
        """
        plain = self.view(np.ndarray)
        before = plain[indices].tobytes()
        plain[indices] = value
        if plain[indices].tobytes() != before:
            self.memory.changed()


def checked(array: np.ndarray, memory: MemoryState) -> BoundsCheckedArray:
    """Make a view of an array whose accesses are checked (same data, no copy).

    :param array: array to check.
    :param memory: told when the kernel changes a value.
    :return: the view.
    """
    view = array.view(BoundsCheckedArray)
    view.memory = memory
    return view
