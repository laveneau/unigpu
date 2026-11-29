"""OpenCL backend (PyOpenCL): NVIDIA, AMD and Intel GPUs, CPUs (POCL), FPGAs...

Every installed OpenCL platform (ICD) is discovered, with all its devices.
Kernels are translated to OpenCL C 1.2; those that use the warps need the subgroups of
the device (:mod:`~unigpu.backends.opencl_subgroups`).
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Any, List, Optional

from ..compiler import types as T
from ..compiler.dialects import OpenCLDialect
from ..compiler.interface import SlotKind, TranslatedProgram
from ..core.device import Device, DeviceInfo, DeviceSpecs, DeviceType, Platform
from ..core.dims import Extent3
from ..core.launch import LaunchConfig
from ..core.memory import MIN_ALLOCATION, Buffer
from ..core.options import JitOptions
from ..core.provider import BackendUnavailableError, PlatformProvider
from ..core.streams import Stream, TimestampEvent
from ..errors import CompilationError, LaunchError, UnigpuError
from .opencl_subgroups import warps_of
from .translated import BoundArgument, KernelLaunch, TranslatingDriver
from .translation import KernelTranslation, translation_in

#: Compilation option matching ``fastmath=True``.
FAST_MATH_OPTION = "-cl-fast-relaxed-math"

#: Empty kernel whose end timestamps an event, where markers are not timestamped.
TIMESTAMP_KERNEL = "__kernel void _ug_timestamp(void) {}"


def import_pyopencl():
    """Import PyOpenCL.

    :raises BackendUnavailableError: if it is not installed.
    """
    try:
        import pyopencl
    except ImportError:
        raise BackendUnavailableError("PyOpenCL is not installed "
                                      "(pip install pyopencl)") from None
    return pyopencl


def _device_type(cl, flags: int) -> DeviceType:
    for cl_type, device_type in ((cl.device_type.GPU, DeviceType.GPU),
                                 (cl.device_type.ACCELERATOR, DeviceType.ACCELERATOR),
                                 (cl.device_type.CPU, DeviceType.CPU)):
        if flags & cl_type:
            return device_type
    return DeviceType.ACCELERATOR


def device_info(cl, device) -> DeviceInfo:
    """Characteristics of a ``pyopencl.Device``."""
    sizes = [*device.max_work_item_sizes, 1, 1, 1]
    return DeviceSpecs(
        name=device.name.strip(), vendor=device.vendor.strip(),
        device_type=_device_type(cl, device.type), compute_units=device.max_compute_units,
        max_threads_per_block=device.max_work_group_size, max_block_dims=Extent3(*sizes[:3]),
        shared_memory_per_block=device.local_mem_size, global_memory=device.global_mem_size,
        supports_float64="cl_khr_fp64" in device.extensions,
        driver_version=f"{device.version.strip()} — driver {device.driver_version.strip()}",
        max_allocation=device.max_mem_alloc_size)


class OpenCLDevice(Device["OpenCLPlatform"]):
    """OpenCL device."""

    #: the ``pyopencl.Device``.
    cl_device: Any

    def __init__(self, platform: OpenCLPlatform, index: int, cl_device: Any):
        super().__init__(platform, index, device_info(platform.cl, cl_device))
        self.cl_device = cl_device

    def create_driver(self) -> OpenCLDriver:
        return OpenCLDriver(self, self.platform.cl, translation_in(self.dialect()))

    def dialect(self) -> OpenCLDialect:
        """OpenCL C, with ``double`` and the subgroups if the device supports them."""
        fp64 = self.info.supports_float64
        return OpenCLDialect(default_float=T.FLOAT64 if fp64 else T.FLOAT32,
                             supports_float64=fp64,
                             warps=warps_of(self.cl_device, self.platform.cl.Error))


class OpenCLPlatform(Platform):
    """OpenCL platform (an ICD driver)."""

    #: PyOpenCL, and its platform.
    cl: Any
    cl_platform: Any

    def __init__(self, cl, index: int, cl_platform: Any):
        super().__init__("opencl", index, (cl_platform.name.strip(), cl_platform.vendor.strip(),
                                           cl_platform.version.strip()))
        self.cl = cl
        self.cl_platform = cl_platform

    def _discover_devices(self) -> List[OpenCLDevice]:
        return [OpenCLDevice(self, i, d) for i, d in enumerate(self.cl_platform.get_devices())]


class OpenCLProvider(PlatformProvider):
    """Discover the installed OpenCL platforms.

    :param loader: function importing PyOpenCL (replaceable in tests).
    """

    backend = "opencl"
    label = "OpenCL (PyOpenCL)"

    def __init__(self, loader=import_pyopencl):
        super().__init__()
        self._loader = loader

    def _discover_platforms(self) -> List[OpenCLPlatform]:
        cl = self._loader()
        try:
            platforms = cl.get_platforms()
        except cl.Error as error:
            raise BackendUnavailableError(f"no OpenCL driver installed ({error})") from None
        return [OpenCLPlatform(cl, i, p) for i, p in enumerate(platforms)]


class OpenCLStream(Stream["OpenCLDriver"]):
    """OpenCL stream = in-order command queue (``cl.CommandQueue``)."""

    queue: Any

    def __init__(self, driver: OpenCLDriver, queue: Any):
        super().__init__(driver)
        self.queue = queue

    def synchronize(self) -> None:
        self.queue.finish()


class OpenCLEvent(TimestampEvent["OpenCLDriver", OpenCLStream]):
    """OpenCL event: command of the stream timestamped by the driver."""

    def __init__(self, driver: OpenCLDriver, timing: bool = True):
        super().__init__(driver, timing)
        self._marker: Optional[Any] = None

    def _record(self, stream: OpenCLStream) -> None:
        self._marker = self.driver.enqueue_timestamp(stream.queue)

    def synchronize(self) -> None:
        if self._marker is not None:
            self._marker.wait()

    def query(self) -> bool:
        if self._marker is None:
            return False
        status = self._marker.command_execution_status
        return status == self.driver.cl.command_execution_status.COMPLETE

    def wait(self, stream: Any = 0) -> None:
        if self._marker is not None:
            queue = self.driver.resolve_stream(stream).queue
            self.driver.cl.enqueue_barrier(queue, wait_for=[self._marker])

    def timestamp_ns(self) -> int:
        if self._marker is None:
            raise UnigpuError("event not recorded")
        return self._marker.profile.end


class OpenCLBuffer(Buffer[OpenCLStream]):
    """``cl.Buffer``; copies respect the order of the streams."""

    driver: OpenCLDriver
    handle: Any

    def __init__(self, driver: OpenCLDriver, nbytes: int):
        super().__init__(nbytes)
        driver.device.check_allocation(nbytes)
        cl = driver.cl
        self.driver = driver
        self.handle = cl.Buffer(driver.context, cl.mem_flags.READ_WRITE,
                                size=max(nbytes, MIN_ALLOCATION))

    def _queue(self, stream: OpenCLStream) -> Any:
        self.driver.order_with_default_stream(stream)
        return stream.queue

    def write(self, data, stream: OpenCLStream) -> None:
        self.driver.cl.enqueue_copy(self._queue(stream), self.handle, data)

    def read(self, out, stream: OpenCLStream) -> None:
        self.driver.cl.enqueue_copy(self._queue(stream), out, self.handle)

    def copy_from(self, other: OpenCLBuffer, stream: OpenCLStream) -> None:
        self.driver.cl.enqueue_copy(self._queue(stream), self.handle, other.handle,
                                    byte_count=other.nbytes)


class OpenCLKernel(ABC):
    """Compiled kernel, with its limits read before any argument is set.

    Afterwards, ``CL_KERNEL_LOCAL_MEM_SIZE`` also counts, on the drivers that
    follow the specification, the dynamic local memory of the previous launch.
    """

    kernel: Any
    max_threads: int
    static_shared: int


@dataclass(frozen=True)
class MeasuredKernel(OpenCLKernel):
    """OpenCL kernel measured right after its build."""

    kernel: Any
    max_threads: int
    static_shared: int


def _build_options(program: TranslatedProgram, options: JitOptions) -> List[str]:
    """Options of the OpenCL compiler for ``program``."""
    return [*program.build_options, *([FAST_MATH_OPTION] if options.fastmath else [])]


class OpenCLDriver(TranslatingDriver[OpenCLBuffer, OpenCLStream, OpenCLEvent]):
    """OpenCL driver: one context, and one command queue per stream."""

    #: PyOpenCL, the ``pyopencl.Device`` and its context.
    cl: Any
    cl_device: Any
    context: Any

    def __init__(self, device: OpenCLDevice, cl, translation: KernelTranslation):
        super().__init__(device, translation)
        self.cl = cl
        self.cl_device = device.cl_device
        self.context = cl.Context([device.cl_device])
        self._default = OpenCLStream(self, self._new_queue())
        self._markers_timestamped = self._markers_have_timestamps()
        self._timestamp_kernel = None

    def _new_queue(self):
        profiling = self.cl.command_queue_properties.PROFILING_ENABLE
        return self.cl.CommandQueue(self.context, properties=profiling)

    def _markers_have_timestamps(self) -> bool:
        """Does the driver timestamp the markers? (Mesa's RustiCL gives zeros.)"""
        marker = self.cl.enqueue_marker(self._default.queue)
        marker.wait()
        try:
            return marker.profile.end > 0
        except self.cl.Error:  # PROFILING_INFO_NOT_AVAILABLE
            return False

    def enqueue_timestamp(self, queue: Any) -> Any:
        """Command whose end is the instant of an event: a marker, or an empty kernel
        where markers are not timestamped (every driver timestamps kernels)."""
        if self._markers_timestamped:
            return self.cl.enqueue_marker(queue)
        if self._timestamp_kernel is None:
            program = self.cl.Program(self.context, TIMESTAMP_KERNEL).build()
            self._timestamp_kernel = self.cl.Kernel(program, "_ug_timestamp")
        return self.cl.enqueue_nd_range_kernel(queue, self._timestamp_kernel, (1,), (1,))

    # -- memory, streams, events ----------------------------------------------------------
    def allocate(self, nbytes: int) -> OpenCLBuffer:
        return OpenCLBuffer(self, nbytes)

    @property
    def default_stream(self) -> OpenCLStream:
        return self._default

    def create_stream(self) -> OpenCLStream:
        return OpenCLStream(self, self._new_queue())

    def create_event(self, timing: bool = True) -> OpenCLEvent:
        return OpenCLEvent(self, timing)

    # -- compilation and launch -----------------------------------------------------------
    def _build(self, program: TranslatedProgram, options: JitOptions) -> OpenCLKernel:
        kernel = self.cl.Kernel(self._program(program, options), program.kernel_name)
        info = self.cl.kernel_work_group_info
        return MeasuredKernel(kernel,
                              kernel.get_work_group_info(info.WORK_GROUP_SIZE, self.cl_device),
                              kernel.get_work_group_info(info.LOCAL_MEM_SIZE, self.cl_device))

    def _program(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """The built ``cl.Program``.

        :raises CompilationError: if the OpenCL compiler rejects the source.
        """
        try:
            return self.cl.Program(self.context, program.source).build(
                options=_build_options(program, options))
        except self.cl.Error as error:
            raise CompilationError(f"the OpenCL compiler rejected the kernel:\n{error}",
                                   program.source) from None

    def _enqueue(self, launch: KernelLaunch, stream: OpenCLStream) -> None:
        handle: OpenCLKernel = launch.compiled.handle
        config = launch.config
        self._check_kernel_limits(handle, config)
        handle.kernel.set_args(*[self._argument_value(a) for a in launch.arguments])
        global_size = tuple(g * b for g, b in zip(config.griddim, config.blockdim))
        self.cl.enqueue_nd_range_kernel(stream.queue, handle.kernel, global_size,
                                        tuple(config.blockdim))

    def _argument_value(self, argument: BoundArgument) -> Any:
        kind = argument.slot.kind
        if kind is SlotKind.BUFFER:
            return argument.value.handle
        if kind is SlotKind.DYNAMIC_SHARED:
            return self.cl.LocalMemory(max(argument.value, 1))
        return argument.value

    def _check_kernel_limits(self, kernel: OpenCLKernel, config: LaunchConfig) -> None:
        if config.threads_per_block > kernel.max_threads:
            raise LaunchError(f"this kernel accepts at most {kernel.max_threads} threads per "
                              f"block on {self.device.name} ({config.threads_per_block} "
                              "requested)")
        available = self.device.info.shared_memory_per_block
        if kernel.static_shared + config.sharedmem > available:
            raise LaunchError(f"not enough shared memory: {kernel.static_shared} + "
                              f"{config.sharedmem} bytes requested, {available} available")
