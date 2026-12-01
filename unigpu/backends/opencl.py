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
    """Import PyOpenCL only when it is needed: it is optional.

    :return: the module.
    :raises BackendUnavailableError: if it is not installed.
    """
    try:
        import pyopencl
    except ImportError:
        raise BackendUnavailableError("PyOpenCL is not installed "
                                      "(pip install pyopencl)") from None
    return pyopencl


def _device_type(cl, flags: int) -> DeviceType:
    """Convert the type of a device.

    :param cl: PyOpenCL.
    :param flags: OpenCL types of the device, combined.
    :return: the first one among GPU, accelerator and CPU (an accelerator for an unknown type).
    """
    for cl_type, device_type in ((cl.device_type.GPU, DeviceType.GPU),
                                 (cl.device_type.ACCELERATOR, DeviceType.ACCELERATOR),
                                 (cl.device_type.CPU, DeviceType.CPU)):
        if flags & cl_type:
            return device_type
    return DeviceType.ACCELERATOR


def device_info(cl, device) -> DeviceInfo:
    """Read the characteristics of a device.

    :param cl: PyOpenCL.
    :param device: the ``pyopencl.Device``.
    :return: its characteristics.
    """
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
    """OpenCL device.

    :param platform: platform of the device.
    :param index: rank of the device on its platform.
    :param cl_device: the ``pyopencl.Device``.
    """

    #: the ``pyopencl.Device``.
    cl_device: Any

    def __init__(self, platform: OpenCLPlatform, index: int, cl_device: Any):
        """Read the characteristics of the device."""
        super().__init__(platform, index, device_info(platform.cl, cl_device))
        self.cl_device = cl_device

    def create_driver(self) -> OpenCLDriver:
        """Create a driver that translates the kernels to OpenCL C, with its own cache."""
        return OpenCLDriver(self, self.platform.cl, translation_in(self.dialect()))

    def dialect(self) -> OpenCLDialect:
        """Choose the OpenCL C that the device supports.

        :return: the dialect, with ``double`` and the subgroups if the device has them.
        """
        fp64 = self.info.supports_float64
        return OpenCLDialect(default_float=T.FLOAT64 if fp64 else T.FLOAT32,
                             supports_float64=fp64,
                             warps=warps_of(self.cl_device, self.platform.cl.Error))


class OpenCLPlatform(Platform):
    """OpenCL platform (an ICD driver).

    :param cl: PyOpenCL.
    :param index: rank of the platform.
    :param cl_platform: the ``pyopencl.Platform``.
    """

    #: PyOpenCL, and its platform.
    cl: Any
    cl_platform: Any

    def __init__(self, cl, index: int, cl_platform: Any):
        """Read the name, the vendor and the version given by the driver."""
        super().__init__("opencl", index, (cl_platform.name.strip(), cl_platform.vendor.strip(),
                                           cl_platform.version.strip()))
        self.cl = cl
        self.cl_platform = cl_platform

    def _discover_devices(self) -> List[OpenCLDevice]:
        """Ask PyOpenCL for the devices of the platform."""
        return [OpenCLDevice(self, i, d) for i, d in enumerate(self.cl_platform.get_devices())]


class OpenCLProvider(PlatformProvider):
    """Discover the installed OpenCL platforms.

    :param loader: function importing PyOpenCL (replaceable in tests).
    """

    backend = "opencl"
    label = "OpenCL (PyOpenCL)"

    def __init__(self, loader=import_pyopencl):
        """Keep the loader, called at the discovery."""
        super().__init__()
        self._loader = loader

    def _discover_platforms(self) -> List[OpenCLPlatform]:
        """Create a platform per driver; PyOpenCL without any driver makes the backend unavailable.
        """
        cl = self._loader()
        try:
            platforms = cl.get_platforms()
        except cl.Error as error:
            raise BackendUnavailableError(f"no OpenCL driver installed ({error})") from None
        return [OpenCLPlatform(cl, i, p) for i, p in enumerate(platforms)]


class OpenCLStream(Stream["OpenCLDriver"]):
    """OpenCL stream = in-order command queue (``cl.CommandQueue``).

    :param driver: driver that created it.
    :param queue: the ``cl.CommandQueue``.
    """

    queue: Any

    def __init__(self, driver: OpenCLDriver, queue: Any):
        """Keep the queue created by the driver."""
        super().__init__(driver)
        self.queue = queue

    def synchronize(self) -> None:
        """Finish the queue."""
        self.queue.finish()


class OpenCLEvent(TimestampEvent["OpenCLDriver", OpenCLStream]):
    """OpenCL event: command of the stream timestamped by the driver.

    :param driver: driver that created it.
    :param timing: is the event used to measure durations?
    """

    def __init__(self, driver: OpenCLDriver, timing: bool = True):
        """Create the event, without any command yet."""
        super().__init__(driver, timing)
        self._marker: Optional[Any] = None

    def _record(self, stream: OpenCLStream) -> None:
        """Enqueue a command whose end is the instant of the event."""
        self._marker = self.driver.enqueue_timestamp(stream.queue)

    def synchronize(self) -> None:
        """Wait for the command; an event not recorded has nothing to wait for."""
        if self._marker is not None:
            self._marker.wait()

    def query(self) -> bool:
        """Read the status of the command; an event not recorded is not reached."""
        if self._marker is None:
            return False
        status = self._marker.command_execution_status
        return status == self.driver.cl.command_execution_status.COMPLETE

    def wait(self, stream: Any = 0) -> None:
        """Enqueue a barrier in the stream; an event not recorded has nothing to wait for."""
        if self._marker is not None:
            queue = self.driver.resolve_stream(stream).queue
            self.driver.cl.enqueue_barrier(queue, wait_for=[self._marker])

    def timestamp_ns(self) -> int:
        """Read when the device ended the command, or raise an error if the event is not recorded.
        """
        if self._marker is None:
            raise UnigpuError("event not recorded")
        return self._marker.profile.end


class OpenCLBuffer(Buffer[OpenCLStream]):
    """``cl.Buffer``; copies respect the order of the streams.

    :param driver: driver of the device.
    :param nbytes: size in bytes.
    """

    driver: OpenCLDriver
    handle: Any

    def __init__(self, driver: OpenCLDriver, nbytes: int):
        """Check the size against the limit of the device before allocating the memory."""
        super().__init__(nbytes)
        driver.device.check_allocation(nbytes)
        cl = driver.cl
        self.driver = driver
        self.handle = cl.Buffer(driver.context, cl.mem_flags.READ_WRITE,
                                size=max(nbytes, MIN_ALLOCATION))

    def _queue(self, stream: OpenCLStream) -> Any:
        """Prepare a stream for a copy.

        :param stream: stream on which to copy.
        :return: its queue, once the other streams are ordered with the default one.
        """
        self.driver.order_with_default_stream(stream)
        return stream.queue

    def write(self, data, stream: OpenCLStream) -> None:
        """Enqueue the copy, and wait for its end (default behaviour of PyOpenCL)."""
        self.driver.cl.enqueue_copy(self._queue(stream), self.handle, data)

    def read(self, out, stream: OpenCLStream) -> None:
        """Enqueue the copy, and wait for its end (default behaviour of PyOpenCL)."""
        self.driver.cl.enqueue_copy(self._queue(stream), out, self.handle)

    def copy_from(self, other: OpenCLBuffer, stream: OpenCLStream) -> None:
        """Enqueue the copy of the bytes of the other buffer."""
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
    """Choose the options of the OpenCL compiler.

    :param program: translated program, which may need its own options.
    :param options: options of the kernel (``fastmath`` only).
    :return: options of both.
    """
    return [*program.build_options, *([FAST_MATH_OPTION] if options.fastmath else [])]


class OpenCLDriver(TranslatingDriver[OpenCLBuffer, OpenCLStream, OpenCLEvent]):
    """OpenCL driver: one context, and one command queue per stream.

    :param device: device of the driver.
    :param cl: PyOpenCL.
    :param translation: programs of the kernels, in OpenCL C.
    """

    #: PyOpenCL, the ``pyopencl.Device`` and its context.
    cl: Any
    cl_device: Any
    context: Any

    def __init__(self, device: OpenCLDevice, cl, translation: KernelTranslation):
        """Create the context and the default stream, then test whether the markers have timestamps.
        """
        super().__init__(device, translation)
        self.cl = cl
        self.cl_device = device.cl_device
        self.context = cl.Context([device.cl_device])
        self._default = OpenCLStream(self, self._new_queue())
        self._markers_timestamped = self._markers_have_timestamps()
        self._timestamp_kernel = None

    def _new_queue(self):
        """Create a command queue, in order and with the timestamps.

        :return: the ``cl.CommandQueue``.
        """
        profiling = self.cl.command_queue_properties.PROFILING_ENABLE
        return self.cl.CommandQueue(self.context, properties=profiling)

    def _markers_have_timestamps(self) -> bool:
        """Try a marker: some drivers do not timestamp them (Mesa's RustiCL gives zeros).

        :return: true if the driver timestamps the markers.
        """
        marker = self.cl.enqueue_marker(self._default.queue)
        marker.wait()
        try:
            return marker.profile.end > 0
        except self.cl.Error:  # PROFILING_INFO_NOT_AVAILABLE
            return False

    def enqueue_timestamp(self, queue: Any) -> Any:
        """Enqueue a command whose end is the instant of an event: a marker, or an empty kernel
        where markers are not timestamped (every driver timestamps kernels).

        :param queue: the ``cl.CommandQueue``.
        :return: the ``cl.Event`` of the command.
        """
        if self._markers_timestamped:
            return self.cl.enqueue_marker(queue)
        if self._timestamp_kernel is None:
            program = self.cl.Program(self.context, TIMESTAMP_KERNEL).build()
            self._timestamp_kernel = self.cl.Kernel(program, "_ug_timestamp")
        return self.cl.enqueue_nd_range_kernel(queue, self._timestamp_kernel, (1,), (1,))

    # -- memory, streams, events ----------------------------------------------------------
    def allocate(self, nbytes: int) -> OpenCLBuffer:
        """Allocate a ``cl.Buffer``."""
        return OpenCLBuffer(self, nbytes)

    @property
    def default_stream(self) -> OpenCLStream:
        """Stream created with the driver."""
        return self._default

    def create_stream(self) -> OpenCLStream:
        """Create a stream with its own command queue."""
        return OpenCLStream(self, self._new_queue())

    def create_event(self, timing: bool = True) -> OpenCLEvent:
        """Create an event timestamped by the device."""
        return OpenCLEvent(self, timing)

    # -- compilation and launch -----------------------------------------------------------
    def _build(self, program: TranslatedProgram, options: JitOptions) -> OpenCLKernel:
        """Compile the source, and read the limits of the kernel before its first launch."""
        kernel = self.cl.Kernel(self._program(program, options), program.kernel_name)
        info = self.cl.kernel_work_group_info
        return MeasuredKernel(kernel,
                              kernel.get_work_group_info(info.WORK_GROUP_SIZE, self.cl_device),
                              kernel.get_work_group_info(info.LOCAL_MEM_SIZE, self.cl_device))

    def _program(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """Compile the source of a program.

        :param program: translated program.
        :param options: options of the kernel (``fastmath`` only).
        :return: the built ``cl.Program``.
        :raises CompilationError: if the OpenCL compiler rejects the source.
        """
        try:
            return self.cl.Program(self.context, program.source).build(
                options=_build_options(program, options))
        except self.cl.Error as error:
            raise CompilationError(f"the OpenCL compiler rejected the kernel:\n{error}",
                                   program.source) from None

    def _enqueue(self, launch: KernelLaunch, stream: OpenCLStream) -> None:
        """Check the limits of the kernel, then give its total number of threads, as OpenCL expects.
        """
        handle: OpenCLKernel = launch.compiled.handle
        config = launch.config
        self._check_kernel_limits(handle, config)
        handle.kernel.set_args(*[self._argument_value(a) for a in launch.arguments])
        global_size = tuple(g * b for g, b in zip(config.griddim, config.blockdim))
        self.cl.enqueue_nd_range_kernel(stream.queue, handle.kernel, global_size,
                                        tuple(config.blockdim))

    def _argument_value(self, argument: BoundArgument) -> Any:
        """Convert an argument for PyOpenCL.

        :param argument: value and slot.
        :return: the ``cl.Buffer``, the dynamic local memory (at least one byte) or the scalar.
        """
        kind = argument.slot.kind
        if kind is SlotKind.BUFFER:
            return argument.value.handle
        if kind is SlotKind.DYNAMIC_SHARED:
            return self.cl.LocalMemory(max(argument.value, 1))
        return argument.value

    def _check_kernel_limits(self, kernel: OpenCLKernel, config: LaunchConfig) -> None:
        """Check a launch against the limits of its compiled kernel.

        :param kernel: compiled kernel.
        :param config: parameters of the launch.
        :raises LaunchError: if it has too many threads per block, or not enough shared memory
            for the static and the dynamic one together.
        """
        if config.threads_per_block > kernel.max_threads:
            raise LaunchError(f"this kernel accepts at most {kernel.max_threads} threads per "
                              f"block on {self.device.name} ({config.threads_per_block} "
                              "requested)")
        available = self.device.info.shared_memory_per_block
        if kernel.static_shared + config.sharedmem > available:
            raise LaunchError(f"not enough shared memory: {kernel.static_shared} + "
                              f"{config.sharedmem} bytes requested, {available} available")
