"""numba's CUDA simulator (``NUMBA_ENABLE_CUDASIM=1``): what it lacks, added."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Dict

import numpy as np

from ... import lang
from ...lang.deferred import DeferredInteger


#: Primitives that are integers, not objects with attributes or functions.
_INTEGERS = ("warpsize", "laneid")


def is_cuda_simulator(module: Any) -> bool:
    """Recognize numba's simulator (``NUMBA_ENABLE_CUDASIM=1``).

    :param module: the numba module.
    :return: true if the simulator replaces numba-cuda.
    """
    return hasattr(module, "FakeCUDAKernel")


class SimulatorScalarType(ABC):
    """Scalar type usable by numba's simulator.

    It converts to a NumPy dtype (``dtype`` attribute) and stays callable like
    ``np.float32`` (``gpu.float32(x)``).
    """

    dtype: np.dtype
    itemsize: int

    @abstractmethod
    def __call__(self, *args: Any) -> Any:
        """Make a value of this type (``gpu.float32(x)``).

        :param args: arguments of the NumPy type.
        :return: the NumPy value.
        """


class CallableScalarType(SimulatorScalarType):
    """Scalar type made from a NumPy scalar type, which it calls.

    :param np_type: the NumPy type (``np.float32``).
    """

    def __init__(self, np_type: Any):
        """Read the dtype of the NumPy type and its size."""
        self._np_type = np_type
        self.dtype = np.dtype(np_type)
        self.itemsize = self.dtype.itemsize

    def __call__(self, *args: Any) -> Any:
        """Call the NumPy type."""
        return self._np_type(*args)

    def __repr__(self) -> str:
        """Name the type for the messages.

        :return: for example ``<simulation type float32>``.
        """
        return f"<simulation type {self.dtype}>"


class SimulatorPrimitive(ABC):
    """Primitive imported on its own (``from unigpu import grid``), for the simulator.

    numba's simulator only creates ``threadIdx``, ``grid``... while a kernel
    runs, in a fake module: this proxy fetches them there at call time.
    """

    @abstractmethod
    def __getattr__(self, attribute: str) -> Any:
        """Read an attribute of the primitive (``threadIdx.x``).

        :param attribute: name of the attribute.
        :return: its value for the running thread.
        """

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the primitive (``grid(1)``).

        :param args: arguments of the call.
        :param kwargs: named arguments of the call.
        :return: result of the primitive for the running thread.
        """


def _in_kernel_context(name: str) -> Any:
    """Find a primitive in the context of the running kernel.

    :param name: name of the primitive.
    :return: the primitive, or its value for an integer.
    """
    from numba.cuda.simulator.kernel import _get_kernel_context
    return getattr(_get_kernel_context(), name)


class KernelContextProxy(SimulatorPrimitive):
    """Proxy that fetches the primitive in the context of the running kernel.

    :param name: name of the primitive.
    """

    def __init__(self, name: str):
        """Keep the name: the primitive does not exist outside a kernel."""
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        """Fetch the primitive, then read its attribute."""
        return getattr(_in_kernel_context(self._name), attribute)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Fetch the primitive, then call it."""
        return _in_kernel_context(self._name)(*args, **kwargs)


def simulator_objects() -> Dict[int, Any]:
    """Create what replaces the objects of unigpu in numba's simulator: proxies of the primitives,
    integers read when they are used, and scalar types.

    :return: identity of an object of unigpu → its equivalent.
    """
    objects: Dict[int, Any] = {id(getattr(lang, name)): KernelContextProxy(name)
                               for name in lang.PRIMITIVE_NAMES if name not in _INTEGERS}
    objects.update({id(getattr(lang, name)): DeferredInteger(name,
                                                             partial(_in_kernel_context, name))
                    for name in _INTEGERS})
    objects.update({id(getattr(lang, name)): CallableScalarType(getattr(lang, name))
                    for name in lang.DTYPE_NAMES})
    return objects


def add_missing_types(module: Any) -> None:
    """Give ``module`` the scalar types of numba that it does not export.

    A kernel writes ``gpu.float16`` like ``gpu.float32``, which becomes
    ``cuda.float16``: numba-cuda however exports ``float32`` but not ``float16``.

    :param module: numba module, completed by this function.
    """
    try:
        from numba import types as numba_types
    except ImportError:  # fake module of the tests
        return
    for name in lang.DTYPE_NAMES:
        if not hasattr(module, name) and hasattr(numba_types, name):
            setattr(module, name, getattr(numba_types, name))


def patch_cuda_simulator(module: Any) -> None:
    """Add the types (``cuda.float32``...) to the fake module of numba's simulator.

    The simulator does not expose them, and its dynamic shared memory requires
    a type with ``itemsize``: :class:`SimulatorScalarType` satisfies both.

    :param module: numba's simulator.
    """
    from numba.cuda.simulator import kernelapi

    for name in lang.DTYPE_NAMES:
        if not isinstance(getattr(kernelapi.FakeCUDAModule, name, None), SimulatorScalarType):
            setattr(kernelapi.FakeCUDAModule, name, CallableScalarType(getattr(lang, name)))
