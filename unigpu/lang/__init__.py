"""Kernel language: everything used *inside* a kernel.

The names are the same as in ``numba.cuda``: a kernel written with
``unigpu`` is a valid numba-cuda kernel (and conversely, as long as it
stays within the common core).
"""

import numpy as np

from .runtime import Geometry, KernelRuntime, activated, current_runtime
from .stubs import (
    ATOMIC_UPDATES, PREDICATE_MESSAGE, GeometryStub, Namespace, atomic, blockDim, blockIdx,
    const, grid, gridDim, gridsize, laneid, local, shared, syncthreads, syncthreads_and,
    syncthreads_count, syncthreads_or, syncwarp, threadIdx, warpsize,
)

# Scalar types: the same objects as NumPy's (``gpu.float32(x)``, ``dtype=gpu.int32``).
float16 = np.float16
float32 = np.float32
float64 = np.float64
int8 = np.int8
int16 = np.int16
int32 = np.int32
int64 = np.int64
uint8 = np.uint8
uint16 = np.uint16
uint32 = np.uint32
uint64 = np.uint64
boolean = np.bool_

#: Exported types (same names in ``numba.cuda``).
DTYPE_NAMES = ("float16", "float32", "float64", "int8", "int16", "int32", "int64",
               "uint8", "uint16", "uint32", "uint64", "boolean")

#: Exported primitives (same names in ``numba.cuda``).
PRIMITIVE_NAMES = ("threadIdx", "blockIdx", "blockDim", "gridDim", "grid", "gridsize",
                   "syncthreads", "syncthreads_count", "syncthreads_and", "syncthreads_or",
                   "syncwarp", "warpsize", "laneid", "shared", "local", "const", "atomic")

__all__ = [
    "threadIdx", "blockIdx", "blockDim", "gridDim", "grid", "gridsize", "syncthreads",
    "syncthreads_count", "syncthreads_and", "syncthreads_or", "shared", "local", "const",
    "atomic", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8",
    "uint16", "uint32", "uint64", "boolean", "ATOMIC_UPDATES", "DTYPE_NAMES", "Geometry",
    "PREDICATE_MESSAGE", "syncwarp", "warpsize", "laneid",
    "GeometryStub", "KernelRuntime", "Namespace", "PRIMITIVE_NAMES", "activated",
    "current_runtime",
]
