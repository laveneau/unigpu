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
    """True if ``module`` is numba's simulator (``NUMBA_ENABLE_CUDASIM=1``)."""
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
        """Value of this type (``gpu.float32(x)``)."""


class CallableScalarType(SimulatorScalarType):
    """Scalar type made from a NumPy scalar type, which it calls."""

    def __init__(self, np_type: Any):
        self._np_type = np_type
        self.dtype = np.dtype(np_type)
        self.itemsize = self.dtype.itemsize

    def __call__(self, *args: Any) -> Any:
        return self._np_type(*args)

    def __repr__(self) -> str:
        return f"<simulation type {self.dtype}>"


class SimulatorPrimitive(ABC):
    """Primitive imported on its own (``from unigpu import grid``), for the simulator.

    numba's simulator only creates ``threadIdx``, ``grid``... while a kernel
    runs, in a fake module: this proxy fetches them there at call time.
    """

    @abstractmethod
    def __getattr__(self, attribute: str) -> Any:
        """Attribute of the primitive (``threadIdx.x``)."""

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call of the primitive (``grid(1)``)."""


def _in_kernel_context(name: str) -> Any:
    """Primitive ``name`` in the context of the running kernel."""
    from numba.cuda.simulator.kernel import _get_kernel_context
    return getattr(_get_kernel_context(), name)


class KernelContextProxy(SimulatorPrimitive):
    """Proxy that fetches the primitive in the context of the running kernel."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        return getattr(_in_kernel_context(self._name), attribute)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _in_kernel_context(self._name)(*args, **kwargs)


def simulator_objects() -> Dict[int, Any]:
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
    """
    from numba.cuda.simulator import kernelapi

    for name in lang.DTYPE_NAMES:
        if not isinstance(getattr(kernelapi.FakeCUDAModule, name, None), SimulatorScalarType):
            setattr(kernelapi.FakeCUDAModule, name, CallableScalarType(getattr(lang, name)))
