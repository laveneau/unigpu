"""Device memory: raw buffers and typed arrays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, Optional, Tuple

import numpy as np

from .families import BufferT, StreamT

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


def _as_shape(shape: Any) -> Tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _resolve_shape(shape: Tuple[int, ...], size: int) -> Tuple[int, ...]:
    """Replace a possible ``-1`` dimension and check the number of elements."""
    unknown = [axis for axis, extent in enumerate(shape) if extent == -1]
    if len(unknown) > 1:
        raise ValueError("only one dimension can be -1")
    known = int(np.prod([e for e in shape if e != -1], dtype=np.int64))
    if unknown:
        if known == 0 or size % known:
            raise ValueError(f"cannot reshape {size} elements into shape {shape}")
        shape = (*shape[:unknown[0]], size // known, *shape[unknown[0] + 1:])
    if int(np.prod(shape, dtype=np.int64)) != size:
        raise ValueError(f"cannot reshape {size} elements into shape {shape}")
    return shape


def _bytes_of(array: np.ndarray) -> np.ndarray:
    return array.reshape(-1).view(np.uint8)


class DeviceArray(ABC, Generic[BufferT, StreamT]):
    """Array in device memory (numba's ``DeviceNDArray``): the interface.

    The drivers create :class:`ContiguousDeviceArray` instances; everything
    else depends on this interface.
    """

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
    def shape(self) -> Tuple[int, ...]:
        """Extent of each dimension."""

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """Type of the elements."""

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
    """

    def __init__(self, driver: MemoryManager[BufferT, StreamT], buffer: BufferT, shape: Any,
                 dtype: Any):
        self._driver = driver
        self._buffer = buffer
        self._shape = _as_shape(shape)
        self._dtype = np.dtype(dtype)
        if any(extent < 0 for extent in self._shape):
            raise ValueError(f"negative dimensions: {self._shape}")
        if self.nbytes > buffer.nbytes:
            raise ValueError("the array exceeds the size of its buffer")

    @property
    def driver(self) -> MemoryManager[BufferT, StreamT]:
        return self._driver

    @property
    def buffer(self) -> BufferT:
        return self._buffer

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    # -- properties (same as numpy.ndarray) ---------------------------------------------------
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
        strides, step = [], self.itemsize
        for extent in reversed(self.shape):
            strides.append(step)
            step *= extent
        return tuple(reversed(strides))

    @property
    def device(self) -> Device:
        return self.driver.device

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a 0-dimensional array")
        return self.shape[0]

    def __repr__(self) -> str:
        return (f"<DeviceArray shape={self.shape} dtype={self.dtype} "
                f"on {self.device.key}>")

    def is_c_contiguous(self) -> bool:
        """Always true."""
        return True

    # -- transfers -----------------------------------------------------------------
    def copy_to_host(self, ary: Optional[np.ndarray] = None, stream: Any = 0) -> np.ndarray:
        if ary is not None and (ary.shape != self.shape or ary.dtype != self.dtype):
            raise ValueError(f"incompatible destination: {ary.shape} {ary.dtype} instead "
                             f"of {self.shape} {self.dtype}")
        direct = ary is not None and ary.flags.c_contiguous and ary.flags.writeable
        out = ary if direct else np.empty(self.shape, self.dtype)
        if self.nbytes:
            self.buffer.read(_bytes_of(out), self.driver.resolve_stream(stream))
        if ary is not None and not direct:
            ary[...] = out
            return ary
        return out

    def copy_to_device(self, ary: Any, stream: Any = 0) -> None:
        stream = self.driver.resolve_stream(stream)
        if isinstance(ary, DeviceArray):
            if ary.driver is not self.driver:
                raise ValueError("copy between two different devices is not supported")
            if ary.nbytes != self.nbytes:
                raise ValueError(f"incompatible size: {ary.nbytes} bytes instead of "
                                 f"{self.nbytes}")
            if self.nbytes:
                self.buffer.copy_from(ary.buffer, stream)
            return
        host = np.asarray(ary)
        if host.shape != self.shape:
            raise ValueError(f"incompatible shape: {host.shape} instead of {self.shape}")
        host = np.ascontiguousarray(host, dtype=self.dtype)
        if self.nbytes:
            self.buffer.write(_bytes_of(host), stream)

    # -- views -------------------------------------------------------------------
    def reshape(self, *newshape: Any) -> DeviceArray[BufferT, StreamT]:
        if len(newshape) == 1 and not isinstance(newshape[0], (int, np.integer)):
            newshape = tuple(newshape[0])
        shape = _resolve_shape(_as_shape(newshape), self.size)
        return ContiguousDeviceArray(self.driver, self.buffer, shape, self.dtype)

    def ravel(self) -> DeviceArray[BufferT, StreamT]:
        return self.reshape(self.size)

    def view(self, dtype: Any) -> DeviceArray[BufferT, StreamT]:
        dtype = np.dtype(dtype)
        last = self.shape[-1] * self.itemsize if self.shape else self.itemsize
        if last % dtype.itemsize:
            raise ValueError("the last dimension is not compatible with this type")
        shape = (*self.shape[:-1], last // dtype.itemsize)
        return ContiguousDeviceArray(self.driver, self.buffer, shape, dtype)
