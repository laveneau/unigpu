"""Primitives usable inside a kernel.

The names and signatures are exactly those of ``numba.cuda``, restricted to
the **common core** of CUDA, ROCm/HIP, OpenCL and Metal:

=============================  ===================  ====================  =========================
unigpu                         CUDA C               OpenCL C              Metal
=============================  ===================  ====================  =========================
``threadIdx.x``                ``threadIdx.x``      ``get_local_id(0)``   position in the group
``blockIdx.x``                 ``blockIdx.x``       ``get_group_id(0)``   position of the group
``blockDim.x``                 ``blockDim.x``       ``get_local_size(0)`` size of the group
``gridDim.x``                  ``gridDim.x``        ``get_num_groups(0)`` number of groups
``grid(1)``                    global index         ``get_global_id(0)``  position in the grid
``syncthreads()``              ``__syncthreads()``  ``barrier()``         ``threadgroup_barrier()``
``syncwarp()``                 ``__syncwarp()``     subgroup barrier      ``simdgroup_barrier()``
``warpsize``                   ``warpSize``         size of the subgroup  size of the SIMD-group
``laneid``                     index in the warp    index in the subgroup index in the SIMD-group
``shared.array(shape, dtype)`` ``__shared__``       ``__local``           ``threadgroup``
``local.array(shape, dtype)``  local array          private array         ``thread`` array
``const.array_like(ary)``      ``__constant__``     ``__constant``        ``constant``
``atomic.add(ary, i, v)``      ``atomicAdd``        ``atomic_add``        ``atomic_fetch_add``
=============================  ===================  ====================  =========================

Each primitive delegates its execution to the active
:class:`~unigpu.lang.runtime.KernelRuntime` (simulator); compiled backends
recognize it by its identity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import numbers
import sys
from typing import Any, Callable, Dict, Iterable, Iterator, Tuple, Union

import numpy as np

from ..core.dims import Dim3
from .deferred import DeferredInteger
from .runtime import AtomicUpdate, Geometry, current_runtime

ShapeLike = Union[int, Tuple[int, ...]]


# ---------------------------------------------------------------------------
# Thread position
# ---------------------------------------------------------------------------
class GeometryStub(ABC):
    """``threadIdx``, ``blockIdx``, ``blockDim`` or ``gridDim`` (components x, y, z)."""

    kind: Geometry

    @property
    @abstractmethod
    def x(self) -> int:
        """Component x."""

    @property
    @abstractmethod
    def y(self) -> int:
        """Component y."""

    @property
    @abstractmethod
    def z(self) -> int:
        """Component z."""


class RuntimeGeometry(GeometryStub):
    """Geometry read from the runtime of the current thread.

    :param kind: which position or size to read.
    """

    def __init__(self, kind: Geometry):
        """Keep the kind; the values are read at each use."""
        self.kind = kind

    def __repr__(self) -> str:
        """Show the name of the primitive, without reading it.

        :return: for example ``"unigpu.threadIdx"``.
        """
        return f"unigpu.{self.kind.value}"

    def _value(self) -> Dim3:
        """Read the three components.

        :return: values for the current thread.
        """
        return current_runtime().geometry(self.kind)

    @property
    def x(self) -> int:
        """Component x for the current thread."""
        return self._value().x

    @property
    def y(self) -> int:
        """Component y for the current thread."""
        return self._value().y

    @property
    def z(self) -> int:
        """Component z for the current thread."""
        return self._value().z


threadIdx = RuntimeGeometry(Geometry.THREAD_IDX)
blockIdx = RuntimeGeometry(Geometry.BLOCK_IDX)
blockDim = RuntimeGeometry(Geometry.BLOCK_DIM)
gridDim = RuntimeGeometry(Geometry.GRID_DIM)


def _per_axis(ndim: int, combine: Callable[[int], int]) -> Union[int, Tuple[int, ...]]:
    """Compute a value for each of the first axes.

    :param ndim: number of axes.
    :param combine: gives the value of an axis from its rank.
    :return: the value alone for one axis, otherwise a tuple.
    """
    values = tuple(combine(axis) for axis in range(ndim))
    return values[0] if ndim == 1 else values


def grid(ndim: int) -> Union[int, Tuple[int, ...]]:
    """Global index of the thread: ``blockIdx * blockDim + threadIdx``.

    :param ndim: number of axes, from 1 to 3.
    :return: an integer for ``grid(1)``; a tuple ``(x, y[, z])`` for ``grid(2)`` and ``grid(3)``.
    """
    rt = current_runtime()
    tid, bid, bdim = (rt.geometry(g) for g in (Geometry.THREAD_IDX, Geometry.BLOCK_IDX,
                                                Geometry.BLOCK_DIM))
    return _per_axis(ndim, lambda k: bid[k] * bdim[k] + tid[k])


def gridsize(ndim: int) -> Union[int, Tuple[int, ...]]:
    """Total number of threads of the grid per axis: ``gridDim * blockDim``.

    Used by "grid-stride" loops: ``for i in range(grid(1), n, gridsize(1))``.

    :param ndim: number of axes, from 1 to 3.
    :return: an integer for ``gridsize(1)``, otherwise a tuple ``(x, y[, z])``.
    """
    rt = current_runtime()
    gdim, bdim = rt.geometry(Geometry.GRID_DIM), rt.geometry(Geometry.BLOCK_DIM)
    return _per_axis(ndim, lambda k: gdim[k] * bdim[k])


def read_warpsize() -> int:
    """Number of threads of a warp, which depends on the device (an integer, not a function).

    On an OpenCL device without subgroups, compiling a kernel that uses it is an error.

    :return: the integer, read again at each use.
    """
    return current_runtime().warpsize()


def read_laneid() -> int:
    """Index of the thread in its warp, less than ``warpsize`` (an integer, not a function).

    On an OpenCL device without subgroups, compiling a kernel that uses it is an error.

    :return: the integer, read again at each use.
    """
    return current_runtime().laneid()


#: Integers of the thread, as in numba-cuda: ``warpsize`` and ``laneid``, without call.
warpsize = DeferredInteger("warpsize", read_warpsize)
laneid = DeferredInteger("laneid", read_laneid)


# ---------------------------------------------------------------------------
# Synchronization
# ---------------------------------------------------------------------------
def syncthreads() -> None:
    """Barrier: each thread waits until every thread of the block reaches it.

    Makes the writes to shared memory visible to the whole block. It must be
    reached by *every* thread of the block (never in a divergent branch).
    """
    current_runtime().syncthreads()


def syncwarp() -> None:
    """Barrier: each thread waits until every thread of its **warp** reaches it.

    The other warps do not need to reach it. Their size, ``warpsize``, depends on the
    device. Where this barrier does not exist (OpenCL devices without subgroups, numba's
    simulator), compiling the kernel is an error: ``syncthreads()`` never replaces it.
    """
    current_runtime().syncwarp()


#: Message shared by the simulator and the translator (numba-cuda's rule).
PREDICATE_MESSAGE = ("the predicate of {name}() must be an integer, as in numba-cuda: "
                     "write {name}(int(condition))")


def check_predicate(name: str, predicate: Any) -> None:
    """Check that a predicate is an integer (numba-cuda rejects booleans and floats).

    :param name: name of the primitive, for the error message.
    :param predicate: value given to the primitive.
    :raises TypeError: if it is not an integer.
    """
    if isinstance(predicate, (bool, np.bool_)) or not isinstance(predicate, numbers.Integral):
        raise TypeError(PREDICATE_MESSAGE.format(name=name))


def syncthreads_count(predicate: int) -> int:
    """Barrier that counts the threads of the block whose predicate is non-zero.

    :param predicate: an integer, as in numba-cuda: ``syncthreads_count(int(x > 0))``.
    :return: the number of these threads, the same for the whole block.
    """
    check_predicate("syncthreads_count", predicate)
    return current_runtime().syncthreads_count(predicate != 0)


def syncthreads_and(predicate: int) -> int:
    """Barrier that tells whether the predicate is non-zero for **every** thread of the block.

    :param predicate: an integer, as in numba-cuda.
    :return: 1 if it is, otherwise 0: the same value for the whole block.
    """
    check_predicate("syncthreads_and", predicate)
    count = current_runtime().syncthreads_count(predicate != 0)
    return int(count == current_runtime().geometry(Geometry.BLOCK_DIM).size)


def syncthreads_or(predicate: int) -> int:
    """Barrier that tells whether the predicate is non-zero for **at least one** thread of the
    block.

    :param predicate: an integer, as in numba-cuda.
    :return: 1 if it is, otherwise 0: the same value for the whole block.
    """
    check_predicate("syncthreads_or", predicate)
    return int(current_runtime().syncthreads_count(predicate != 0) > 0)


# ---------------------------------------------------------------------------
# Memory spaces
# ---------------------------------------------------------------------------
class Namespace(ABC):
    """Group primitives under a name (``shared.array``, ``atomic.add``...).

    The attributes are ordinary functions: their identity is stable, which
    lets the compiler recognize them.
    """

    @abstractmethod
    def __iter__(self) -> Iterator[Tuple[str, Callable[..., Any]]]:
        """Go through the primitives of the group.

        :return: name and function of each one.
        """


class PrimitiveGroup(Namespace):
    """Primitives set as attributes of the group.

    :param name: name of the group, after ``unigpu.``.
    :param functions: function of each primitive, by name.
    """

    def __init__(self, name: str, **functions: Callable[..., Any]):
        """Keep the functions as they are, with their identity."""
        self._name = name
        self._functions: Dict[str, Callable[..., Any]] = dict(functions)

    def __getattr__(self, attr: str) -> Callable[..., Any]:
        """Find a primitive of the group.

        :param attr: name of the primitive.
        :return: its function.
        :raises AttributeError: if the group has no such primitive.
        """
        functions = self.__dict__.get("_functions", {})
        if attr not in functions:
            raise AttributeError(f"unigpu.{self.__dict__.get('_name')} has no primitive {attr!r}")
        return functions[attr]

    def __dir__(self) -> Iterable[str]:
        """Add the primitives to the usual attributes, for the completion of the editors.

        :return: names of the attributes.
        """
        return [*super().__dir__(), *self._functions]

    def __repr__(self) -> str:
        """Show the name of the group.

        :return: for example ``"unigpu.shared"``.
        """
        return f"unigpu.{self._name}"

    def __iter__(self) -> Iterator[Tuple[str, Callable[..., Any]]]:
        """Keep the order in which the functions were given."""
        return iter(self._functions.items())


def _normalize_shape(shape: ShapeLike) -> Tuple[int, ...]:
    """Convert the shape given to a primitive to a tuple.

    :param shape: an integer or a tuple of integers.
    :return: the dimensions, as Python integers.
    """
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def shared_array(shape: ShapeLike, dtype: Any, alignment: Any = None) -> np.ndarray:
    """Array in the block's **shared memory** (``__shared__`` in CUDA).

    As in CUDA, all the dynamic arrays of a kernel share the same memory area.

    :param shape: constant known at compile time, an integer or a tuple. ``0`` designates
        *dynamic* shared memory, whose size (in bytes) is the 4th launch parameter:
        ``kernel[grid, block, stream, nbytes](...)``.
    :param dtype: type of the elements, a constant known at compile time.
    :param alignment: accepted for compatibility with numba and ignored.
    :return: the array, common to the threads of the block.
    """
    runtime = current_runtime()
    if _normalize_shape(shape) == (0,):
        return runtime.dynamic_shared_array(np.dtype(dtype))
    caller = sys._getframe(1)
    return runtime.shared_array(_normalize_shape(shape), np.dtype(dtype),
                                site=(caller.f_code, caller.f_lasti))


def local_array(shape: ShapeLike, dtype: Any, alignment: Any = None) -> np.ndarray:
    """Small array **private** to the thread (registers / local memory).

    :param shape: constant known at compile time, an integer or a tuple.
    :param dtype: type of the elements, a constant known at compile time.
    :param alignment: accepted for compatibility with numba and ignored.
    :return: the array of the thread.
    """
    return current_runtime().local_array(_normalize_shape(shape), np.dtype(dtype))


def const_array_like(ndarray: np.ndarray) -> np.ndarray:
    """Copy of a *global* NumPy array in **constant memory** (read-only).

    The values are frozen when the kernel is compiled.

    :param ndarray: the global array.
    :return: the read-only copy.
    """
    current_runtime()
    frozen = np.array(ndarray, copy=True)
    frozen.flags.writeable = False
    return frozen


shared = PrimitiveGroup("shared", array=shared_array)
local = PrimitiveGroup("local", array=local_array)
const = PrimitiveGroup("const", array_like=const_array_like)


# ---------------------------------------------------------------------------
# Atomic operations
# ---------------------------------------------------------------------------
def _python_max(old: Any, value: Any) -> Any:
    """Choose the larger value; a NaN given as ``value`` is never chosen.

    :param old: value in memory.
    :param value: value given by the thread.
    :return: the new value in memory.
    """
    return value if value > old else old


def _python_min(old: Any, value: Any) -> Any:
    """Choose the smaller value; a NaN given as ``value`` is never chosen.

    :param old: value in memory.
    :param value: value given by the thread.
    :return: the new value in memory.
    """
    return value if value < old else old


def _is_nan(value: Any) -> bool:
    """Tell whether a value is a NaN.

    :param value: value of any type.
    :return: false for an integer.
    """
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _nan_aware(choose: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    """Make an operation ignore the NaNs (semantics of ``fmax`` / ``fmin``).

    :param choose: operation on two values, none of which is a NaN.
    :return: operation on any values.
    """
    def update(old: Any, value: Any) -> Any:
        """Choose the other value if one of them is a NaN.

        :param old: value in memory.
        :param value: value given by the thread.
        :return: the new value in memory.
        """
        if _is_nan(old):
            return value
        if _is_nan(value):
            return old
        return choose(old, value)
    return update


#: Semantics of each atomic operation: new value = f(old value, value).
ATOMIC_UPDATES: Dict[str, Callable[[Any, Any], Any]] = {
    "add": lambda old, v: old + v,
    "sub": lambda old, v: old - v,
    "and_": lambda old, v: old & v,
    "or_": lambda old, v: old | v,
    "xor": lambda old, v: old ^ v,
    "exch": lambda old, v: v,
    "inc": lambda old, v: 0 if old >= v else old + 1,
    "dec": lambda old, v: v if (old == 0 or old > v) else old - 1,
    "max": _python_max,
    "min": _python_min,
    "nanmax": _nan_aware(_python_max),
    "nanmin": _nan_aware(_python_min),
}


def _make_atomic(name: str, combine: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    """Make the primitive of an atomic operation.

    :param name: name of the operation.
    :param combine: computes the new value from the old one and that of the thread.
    :return: the function of ``atomic.name``, with its name and its documentation.
    """
    def atomic_operation(ary: np.ndarray, idx: Any, val: Any) -> Any:
        """Update an element atomically.

        :param ary: array to update.
        :param idx: position of the element.
        :param val: value given by the thread.
        :return: the old value of the element.
        """
        update: AtomicUpdate = lambda old: combine(old, val)  # noqa: E731
        return current_runtime().atomic_update(ary, idx, update)

    atomic_operation.__name__ = name
    atomic_operation.__qualname__ = f"atomic.{name}"
    atomic_operation.__doc__ = (f"``atomic.{name}(ary, idx, val)``: updates ``ary[idx]`` "
                                "atomically and returns the old value.")
    return atomic_operation


def atomic_cas(ary: np.ndarray, idx: Any, old: Any, val: Any) -> Any:
    """Compare-and-swap: if ``ary[idx] == old`` then ``ary[idx] = val``.

    :param ary: array to update.
    :param idx: position of the element.
    :param old: expected value.
    :param val: new value.
    :return: the value read before the operation (like ``atomicCAS``).
    """
    return current_runtime().atomic_update(ary, idx, lambda cur: val if cur == old else cur)


atomic = PrimitiveGroup("atomic", cas=atomic_cas,
                   **{name: _make_atomic(name, fn) for name, fn in ATOMIC_UPDATES.items()})
