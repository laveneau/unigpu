"""Device memory: raw buffers and typed arrays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, Optional, Tuple

import numpy as np

from .families import BufferT, StreamT
from .layout import ArrayLayout

if TYPE_CHECKING:  # pragma: no cover
    from .device import Device
    from .driver import MemoryManager

#: Minimum allocated size (some drivers refuse empty buffers).
MIN_ALLOCATION = 4


class Buffer(ABC, Generic[StreamT]):
    """Raw memory area (bytes) on the device.

    Data exchanged with the host are contiguous NumPy ``uint8`` arrays of
    :attr:`nbytes` bytes.
    """

    #: size in bytes
    nbytes: int

    def __init__(self, nbytes: int):
        self.nbytes = int(nbytes)

    @abstractmethod
    def write(self, data: np.ndarray, stream: StreamT) -> None:
        """Host → device copy."""

    @abstractmethod
    def read(self, out: np.ndarray, stream: StreamT) -> None:
        """Device → host copy."""

    @abstractmethod
    def copy_from(self: BufferT, other: BufferT, stream: StreamT) -> None:
        """Device → device copy, from a buffer of the same backend."""


def _bytes_of(array: np.ndarray) -> np.ndarray:
    return array.reshape(-1).view(np.uint8)


class DeviceArray(ABC, Generic[BufferT, StreamT]):
    """Array in device memory (numba's ``DeviceNDArray``), with the properties of NumPy."""

    @property
    @abstractmethod
    def driver(self) -> MemoryManager[BufferT, StreamT]:
        """Memory manager that allocated the buffer."""

    @property
    @abstractmethod
    def buffer(self) -> BufferT:
        """Device memory holding the elements (possibly shared with other arrays)."""

    @property
    @abstractmethod
    def layout(self) -> ArrayLayout:
        """Shape and type of the elements."""

    @property
    def shape(self) -> Tuple[int, ...]:
        """Extent of each dimension."""
        return self.layout.shape

    @property
    def dtype(self) -> np.dtype:
        """Type of the elements."""
        return self.layout.dtype

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.layout.ndim

    @property
    def size(self) -> int:
        """Number of elements."""
        return self.layout.size

    @property
    def itemsize(self) -> int:
        """Size of an element, in bytes."""
        return self.layout.itemsize

    @property
    def nbytes(self) -> int:
        """Size of the elements, in bytes."""
        return self.layout.nbytes

    @property
    def strides(self) -> Tuple[int, ...]:
        """Bytes between two consecutive elements of each dimension."""
        return self.layout.strides

    @property
    @abstractmethod
    def device(self) -> Device:
        """Owning device."""

    @abstractmethod
    def __len__(self) -> int:
        """Extent of the first dimension.

        :raises TypeError: for a 0-dimensional array.
        """

    @abstractmethod
    def is_c_contiguous(self) -> bool:
        """Are the elements contiguous, in C order?"""

    @abstractmethod
    def copy_to_host(self, ary: Optional[np.ndarray] = None, stream: Any = 0) -> np.ndarray:
        """Device → host copy.

        :param ary: destination NumPy array (same shape and type),
            or ``None`` to allocate one.
        :param stream: stream on which to copy (0: default stream).
        :returns: the filled host array.
        """

    @abstractmethod
    def copy_to_device(self, ary: Any, stream: Any = 0) -> None:
        """Host → device copy (NumPy array) or device → device copy.

        :raises ValueError: if the shape or the type differs.
        """

    @abstractmethod
    def reshape(self, *newshape: Any) -> DeviceArray[BufferT, StreamT]:
        """Same data, another shape (a ``-1`` dimension is inferred)."""

    @abstractmethod
    def ravel(self) -> DeviceArray[BufferT, StreamT]:
        """One-dimensional view."""

    @abstractmethod
    def view(self, dtype: Any) -> DeviceArray[BufferT, StreamT]:
        """Reinterpret the bytes with another type (the last dimension adapts)."""


class ContiguousDeviceArray(DeviceArray[BufferT, StreamT]):
    """Device array whose elements are contiguous, in C order.

    Several arrays can share the same :class:`Buffer` (:meth:`reshape`,
    :meth:`ravel`, :meth:`view`).

    :param driver: memory manager that allocated the buffer.
    :param buffer: device memory holding the elements.
    :param layout: shape and type of the elements.
    :raises ValueError: if the elements exceed the buffer.
    """

    def __init__(self, driver: MemoryManager[BufferT, StreamT], buffer: BufferT,
                 layout: ArrayLayout):
        if layout.nbytes > buffer.nbytes:
            raise ValueError("the array exceeds the size of its buffer")
        self._driver = driver
        self._buffer = buffer
        self._layout = layout

    @property
    def driver(self) -> MemoryManager[BufferT, StreamT]:
        return self._driver

    @property
    def buffer(self) -> BufferT:
        return self._buffer

    @property
    def layout(self) -> ArrayLayout:
        return self._layout

    @property
    def device(self) -> Device:
        return self.driver.device

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a 0-dimensional array")
        return self.shape[0]

    def __repr__(self) -> str:
        return f"<DeviceArray shape={self.shape} dtype={self.dtype} on {self.device.key}>"

    def is_c_contiguous(self) -> bool:
        return True

    def copy_to_host(self, ary: Optional[np.ndarray] = None, stream: Any = 0) -> np.ndarray:
        if ary is None:
            return self._read(np.empty(self.shape, self.dtype), stream)
        self._check_destination(ary)
        if ary.flags.c_contiguous and ary.flags.writeable:
            return self._read(ary, stream)
        ary[...] = self._read(np.empty(self.shape, self.dtype), stream)
        return ary

    def _check_destination(self, ary: np.ndarray) -> None:
        if ary.shape != self.shape or ary.dtype != self.dtype:
            raise ValueError(f"incompatible destination: {ary.shape} {ary.dtype} instead "
                             f"of {self.shape} {self.dtype}")

    def _read(self, out: np.ndarray, stream: Any) -> np.ndarray:
        if self.nbytes:
            self.buffer.read(_bytes_of(out), self.driver.resolve_stream(stream))
        return out

    def copy_to_device(self, ary: Any, stream: Any = 0) -> None:
        if not isinstance(ary, DeviceArray):
            self._write(np.asarray(ary), stream)
            return
        self._check_source(ary)
        if self.nbytes:
            self.buffer.copy_from(ary.buffer, self.driver.resolve_stream(stream))

    def _write(self, host: np.ndarray, stream: Any) -> None:
        if host.shape != self.shape:
            raise ValueError(f"incompatible shape: {host.shape} instead of {self.shape}")
        if self.nbytes:
            data = _bytes_of(np.ascontiguousarray(host, dtype=self.dtype))
            self.buffer.write(data, self.driver.resolve_stream(stream))

    def _check_source(self, ary: DeviceArray[Any, Any]) -> None:
        if ary.driver is not self.driver:
            raise ValueError("copy between two different devices is not supported")
        if ary.nbytes != self.nbytes:
            raise ValueError(f"incompatible size: {ary.nbytes} bytes instead of {self.nbytes}")

    def reshape(self, *newshape: Any) -> DeviceArray[BufferT, StreamT]:
        if len(newshape) == 1 and not isinstance(newshape[0], (int, np.integer)):
            newshape = tuple(newshape[0])
        return self._with(self._layout.reshaped(newshape))

    def ravel(self) -> DeviceArray[BufferT, StreamT]:
        return self.reshape(self.size)

    def view(self, dtype: Any) -> DeviceArray[BufferT, StreamT]:
        return self._with(self._layout.viewed_as(dtype))

    def _with(self, layout: ArrayLayout) -> DeviceArray[BufferT, StreamT]:
        return ContiguousDeviceArray(self._driver, self._buffer, layout)
