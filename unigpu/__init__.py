"""unigpu — GPU programming in Python, one API for CUDA, ROCm, OpenCL and Metal.

Kernels are written as with ``numba.cuda`` and run on every detected
platform:

=========  ===========================================  ==========================
backend    hardware                                     how
=========  ===========================================  ==========================
``cuda``   NVIDIA GPUs                                  numba-cuda
``hip``    AMD GPUs (ROCm)                              numba-hip
``metal``  Apple GPUs (macOS, iPadOS)                   translated to Metal
``opencl`` any OpenCL device (GPU, CPU, FPGA)           translated to OpenCL C
``sim``    the CPU, without any dependency              Python simulator
=========  ===========================================  ==========================

Example ::

    import numpy as np
    import unigpu as gpu

    @gpu.jit
    def addition(a, b, c):
        i = gpu.grid(1)
        if i < c.size:
            c[i] = a[i] + b[i]

    a = np.arange(1000, dtype=np.float32)
    d_a = gpu.to_device(a)
    d_c = gpu.device_array_like(a)
    addition[(a.size + 255) // 256, 256](d_a, d_a, d_c)
    print(d_c.copy_to_host())
"""

from .api import (
    DeviceList, close, default_stream, detect, device_array, device_array_like, device_scope,
    event,
    event_elapsed_time, get_current_device, get_platforms, gpus, is_available, list_devices,
    select_device, stream, synchronize, to_device, translate,
)
from .core.device import Device, DeviceInfo, DeviceType, Platform
from .core.memory import DeviceArray
from .core.streams import Event, Stream
from .dispatcher import ConfiguredKernel, DeviceFunction, Kernel, jit
from .errors import (
    CompilationError, DeadlockError, DeviceMemoryError, DeviceNotFoundError,
    DivergentBarrierError, KernelContextError, LaunchError, TranslationError, UnigpuError,
    UnigpuPerformanceWarning,
)
from .lang import (
    atomic, blockDim, blockIdx, boolean, const, float16, float32, float64, grid, gridDim,
    gridsize, int8, int16, int32, int64, laneid, local, shared, syncthreads, syncthreads_and,
    syncthreads_count, syncthreads_or, syncwarp, threadIdx, uint8, uint16, uint32, uint64,
    warpsize,
)

from ._version import __version__ as __version__  # re-exported (source: _version.py)

__all__ = [
    # kernel language
    "threadIdx", "blockIdx", "blockDim", "gridDim", "grid", "gridsize", "syncthreads",
    "syncthreads_count", "syncthreads_and", "syncthreads_or", "syncwarp", "warpsize", "laneid",
    "shared", "local", "const",
    "atomic", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8",
    "uint16", "uint32", "uint64", "boolean",
    # compilation
    "jit", "Kernel", "ConfiguredKernel", "DeviceFunction", "translate",
    # memory, streams, events
    "to_device", "device_array", "device_array_like", "DeviceArray", "synchronize", "stream",
    "default_stream", "event", "event_elapsed_time", "Stream", "Event",
    # platforms and devices
    "get_platforms", "list_devices", "select_device", "get_current_device", "gpus",
    "DeviceList", "device_scope", "detect", "is_available", "close", "Platform", "Device",
    "DeviceInfo", "DeviceType",
    # errors
    "UnigpuError", "DeviceNotFoundError", "KernelContextError", "LaunchError",
    "DeviceMemoryError", "TranslationError", "CompilationError", "DivergentBarrierError",
    "DeadlockError", "UnigpuPerformanceWarning",
]
