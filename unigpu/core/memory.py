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

    :param nbytes: size in bytes.
    :attr:`nbytes` bytes.
    """

    #: size in bytes
    nbytes: int

    def __init__(self, nbytes: int):
        """Keep the size; each backend then allocates its own memory."""
        self.nbytes = int(nbytes)

    @abstractmethod
    def write(self, data: np.ndarray, stream: StreamT) -> None:
        """Copy host data to the device.

        :param data: bytes to copy.
        :param stream: stream on which to copy.
        """

    @abstractmethod
    def read(self, out: np.ndarray, stream: StreamT) -> None:
        """Copy the bytes of the device to the host.

        :param out: destination, filled when the method returns.
        :param stream: stream on which to copy.
        """

    @abstractmethod
    def copy_from(self: BufferT, other: BufferT, stream: StreamT) -> None:
        """Copy a buffer of the same backend inside the device.

        :param other: source.
        :param stream: stream on which to copy.
        """


def _bytes_of(array: np.ndarray) -> np.ndarray:
    """See a contiguous array as bytes, without copying it.

    :param array: contiguous NumPy array.
    :return: one-dimensional ``uint8`` view of its elements.
    """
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
        """Give the extent of the first dimension.

        :return: number of rows of a matrix, number of elements of a vector.
        :raises TypeError: for a 0-dimensional array.
        """

    @abstractmethod
    def is_c_contiguous(self) -> bool:
        """Tell whether the elements are contiguous, in C order.

        :return: true if they are.
        """

    @abstractmethod
    def copy_to_host(self, ary: Optional[np.ndarray] = None, stream: Any = 0) -> np.ndarray:
        """Copy the array to the host.

        :param ary: destination NumPy array (same shape and type), or ``None`` to allocate one.
        :param stream: stream on which to copy (0: default stream).
        :return: the filled host array.
        """

    @abstractmethod
    def copy_to_device(self, ary: Any, stream: Any = 0) -> None:
        """Fill the array, from the host (NumPy array) or from another array of the device.

        :param ary: source.
        :param stream: stream on which to copy (0: default stream).
        :raises ValueError: if the shape of a NumPy array, or the size of a device array,
            differs, or if the device array belongs to another device.
        """

    @abstractmethod
    def reshape(self, *newshape: Any) -> DeviceArray[BufferT, StreamT]:
        """See the same data with another shape.

        :param newshape: dimensions, or a single tuple; a ``-1`` dimension is inferred.
        :return: array that shares the buffer of this one.
        """

    @abstractmethod
    def ravel(self) -> DeviceArray[BufferT, StreamT]:
        """See the same data with a single dimension.

        :return: array that shares the buffer of this one.
        """

    @abstractmethod
    def view(self, dtype: Any) -> DeviceArray[BufferT, StreamT]:
        """Reinterpret the bytes with another type (the last dimension adapts).

        :param dtype: any NumPy type.
        :return: array that shares the buffer of this one.
        """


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
        """Check that the buffer is large enough for the elements."""
        if layout.nbytes > buffer.nbytes:
            raise ValueError("the array exceeds the size of its buffer")
        self._driver = driver
        self._buffer = buffer
        self._layout = layout

    @property
    def driver(self) -> MemoryManager[BufferT, StreamT]:
        """Memory manager given to the constructor."""
        return self._driver

    @property
    def buffer(self) -> BufferT:
        """Buffer given to the constructor."""
        return self._buffer

    @property
    def layout(self) -> ArrayLayout:
        """Layout given to the constructor."""
        return self._layout

    @property
    def device(self) -> Device:
        """Device of the memory manager."""
        return self.driver.device

    def __len__(self) -> int:
        """Read the first dimension of the shape, if there is one."""
        if not self.shape:
            raise TypeError("len() of a 0-dimensional array")
        return self.shape[0]

    def __repr__(self) -> str:
        """Show the shape, the type and the device, without reading the elements.

        :return: text between angle brackets.
        """
        return f"<DeviceArray shape={self.shape} dtype={self.dtype} on {self.device.key}>"

    def is_c_contiguous(self) -> bool:
        """Always true: this class holds no other array."""
        return True

    def copy_to_host(self, ary: Optional[np.ndarray] = None, stream: Any = 0) -> np.ndarray:
        """Read directly into the destination, or through a temporary array if its elements are not
        contiguous."""
        if ary is None:
            return self._read(np.empty(self.shape, self.dtype), stream)
        self._check_destination(ary)
        if ary.flags.c_contiguous and ary.flags.writeable:
            return self._read(ary, stream)
        ary[...] = self._read(np.empty(self.shape, self.dtype), stream)
        return ary

    def _check_destination(self, ary: np.ndarray) -> None:
        """Check that a host array can receive this one.

        :param ary: destination given by the user.
        :raises ValueError: if its shape or its type differs.
        """
        if ary.shape != self.shape or ary.dtype != self.dtype:
            raise ValueError(f"incompatible destination: {ary.shape} {ary.dtype} instead "
                             f"of {self.shape} {self.dtype}")

    def _read(self, out: np.ndarray, stream: Any) -> np.ndarray:
        """Read the buffer (an empty array has nothing to read).

        :param out: contiguous and writable destination.
        :param stream: stream given by the user.
        :return: the filled destination.
        """
        if self.nbytes:
            self.buffer.read(_bytes_of(out), self.driver.resolve_stream(stream))
        return out

    def copy_to_device(self, ary: Any, stream: Any = 0) -> None:
        """Copy between two buffers, or write a host array converted to the type of this one."""
        if not isinstance(ary, DeviceArray):
            self._write(np.asarray(ary), stream)
            return
        self._check_source(ary)
        if self.nbytes:
            self.buffer.copy_from(ary.buffer, self.driver.resolve_stream(stream))

    def _write(self, host: np.ndarray, stream: Any) -> None:
        """Write a host array to the buffer (an empty array has nothing to write).

        :param host: array whose elements are converted to the type of this one.
        :param stream: stream given by the user.
        :raises ValueError: if its shape differs.
        """
        if host.shape != self.shape:
            raise ValueError(f"incompatible shape: {host.shape} instead of {self.shape}")
        if self.nbytes:
            data = _bytes_of(np.ascontiguousarray(host, dtype=self.dtype))
            self.buffer.write(data, self.driver.resolve_stream(stream))

    def _check_source(self, ary: DeviceArray[Any, Any]) -> None:
        """Check that a device array can be copied to this one.

        :param ary: source given by the user.
        :raises ValueError: if it belongs to another device or if its size differs.
        """
        if ary.driver is not self.driver:
            raise ValueError("copy between two different devices is not supported")
        if ary.nbytes != self.nbytes:
            raise ValueError(f"incompatible size: {ary.nbytes} bytes instead of {self.nbytes}")

    def reshape(self, *newshape: Any) -> DeviceArray[BufferT, StreamT]:
        """Accept separate dimensions, or a single sequence of dimensions."""
        if len(newshape) == 1 and not isinstance(newshape[0], (int, np.integer)):
            newshape = tuple(newshape[0])
        return self._with(self._layout.reshaped(newshape))

    def ravel(self) -> DeviceArray[BufferT, StreamT]:
        """Reshape the array to its number of elements."""
        return self.reshape(self.size)

    def view(self, dtype: Any) -> DeviceArray[BufferT, StreamT]:
        """Ask the layout to adapt its last dimension."""
        return self._with(self._layout.viewed_as(dtype))

    def _with(self, layout: ArrayLayout) -> DeviceArray[BufferT, StreamT]:
        """Build an array on the same buffer.

        :param layout: layout of the new array.
        :return: array that shares the buffer of this one.
        """
        return ContiguousDeviceArray(self._driver, self._buffer, layout)
