"""Metal driver: Apple GPUs (Mac and iPad), kernels translated to Metal Shading Language.

Memory uses shared storage (unified memory of Apple chips): copies are plain
memory copies after synchronization. Metal does not support ``float64``.
The driver goes through an :class:`ObjCBridge` (PyObjC, rubicon-objc or
objc_util) to talk to Objective-C.
"""

from __future__ import annotations

import platform
from typing import Any, List

import numpy as np

from ...compiler.dialects import MetalDialect
from ...compiler.interface import SlotKind, TranslatedProgram
from ...core.device import Device, DeviceInfo, DeviceSpecs, DeviceType, Platform, format_bytes
from ...core.dims import Dim3, Extent3
from ...core.launch import LaunchConfig
from ...core.memory import MIN_ALLOCATION, Buffer
from ...core.options import JitOptions
from ...core.streams import HostTimestampEvent, Stream
from ...errors import CompilationError, DeviceMemoryError, LaunchError, UnigpuError
from ..translated import BoundArgument, KernelLaunch, TranslatingDriver
from ..translation import KernelTranslation, translation_in
from .bridge import STORAGE_MODE_SHARED, ObjCBridge, objc_property, objc_send, size_tuple

#: Maximum number of buffers bound to a Metal kernel.
MAX_BUFFER_BINDINGS = 31
#: Dynamic threadgroup memory must be a multiple of 16 bytes.
THREADGROUP_MEMORY_ALIGNMENT = 16
#: Threadgroup size of Apple GPUs, if the bridge cannot read ``MTLSize``.
DEFAULT_THREADGROUP = Extent3(1024, 1024, 1024)


def _round_up(value: int, alignment: int) -> int:
    """Round a size up.

    :param value: size to round.
    :param alignment: number that must divide the result.
    :return: the smallest multiple of ``alignment`` that is not less than ``value``.
    """
    return -(-value // alignment) * alignment


#: Apple mobile systems, by prefix of the model identifier. Python ≥ 3.13
#: names them in ``platform.system()``; earlier versions (Pythonista,
#: Code App...) call themselves "Darwin", but ``platform.machine()`` gives the
#: model of the device (for instance "iPad16,3").
MOBILE_SYSTEMS = {"iPad": "iPadOS", "iPhone": "iOS"}


def _system_version() -> str:
    """Name the host system and its version, for a person to read.

    :return: for example ``"macOS 15.1"`` or ``"iPadOS 18.1"``.
    """
    if platform.system() in MOBILE_SYSTEMS.values():
        return f"{platform.system()} {platform.release()}"
    release = platform.mac_ver()[0]
    for prefix, system in MOBILE_SYSTEMS.items():
        if platform.machine().startswith(prefix):
            return f"{system} {release}".rstrip()
    return f"macOS {release}" if release else platform.platform()


def _optional_size(mtl_device: Any, name: str) -> int:
    """Read a size property that older systems lack (``recommendedMaxWorkingSetSize``...).

    :param mtl_device: the ``MTLDevice``.
    :param name: name of the property.
    :return: size in bytes, 0 if the property does not exist.
    """
    try:
        return int(objc_property(mtl_device, name))
    except AttributeError:
        return 0


def _max_threadgroup(mtl_device: Any) -> Dim3:
    """Read the maximum size of a threadgroup.

    Some bridges (``objc_util``) cannot always return a C structure: the value of Apple GPUs is
    then used. The real limit of each kernel is checked by its pipeline at launch anyway.

    :param mtl_device: the ``MTLDevice``.
    :return: maximum number of threads along each axis.
    """
    try:
        return Extent3(*size_tuple(objc_property(mtl_device, "maxThreadsPerThreadgroup")))
    except Exception:
        return DEFAULT_THREADGROUP


def device_info(mtl_device: Any) -> DeviceInfo:
    """Read the characteristics of a GPU.

    :param mtl_device: the ``MTLDevice``.
    :return: characteristics, without any ``float64`` nor number of compute units.
    """
    block = _max_threadgroup(mtl_device)
    return DeviceSpecs(
        name=str(objc_property(mtl_device, "name")), vendor="Apple",
        device_type=DeviceType.GPU, compute_units=0, max_threads_per_block=block.x,
        max_block_dims=block,
        shared_memory_per_block=int(objc_property(mtl_device, "maxThreadgroupMemoryLength")),
        global_memory=_optional_size(mtl_device, "recommendedMaxWorkingSetSize"),
        supports_float64=False, driver_version=_system_version(),
        max_allocation=_optional_size(mtl_device, "maxBufferLength"))


class MetalDevice(Device["MetalPlatform"]):
    """Metal GPU.

    :param platform_: platform of the GPU.
    :param index: rank of the GPU on its platform.
    :param mtl_device: the ``MTLDevice`` of the GPU.
    """

    #: the ``MTLDevice`` of the GPU.
    mtl_device: Any

    def __init__(self, platform_: MetalPlatform, index: int, mtl_device: Any):
        """Read the characteristics of the GPU."""
        super().__init__(platform_, index, device_info(mtl_device))
        self.mtl_device = mtl_device

    def create_driver(self) -> MetalDriver:
        """Create a driver that translates the kernels to Metal, with its own cache."""
        return MetalDriver(self, self.platform.bridge, translation_in(MetalDialect()))


class MetalPlatform(Platform):
    """Apple Metal platform.

    :param bridge: the bridge to Objective-C.
    """

    #: the bridge to Objective-C.
    bridge: ObjCBridge

    def __init__(self, bridge: ObjCBridge):
        """Give the name of the bridge in place of a version."""
        super().__init__("metal", 0, ("Apple Metal", "Apple", f"via {bridge.name}"))
        self.bridge = bridge

    def _discover_devices(self) -> List[MetalDevice]:
        """Ask the bridge for the GPUs."""
        return [MetalDevice(self, i, d) for i, d in enumerate(self.bridge.devices())]


class MetalStream(Stream["MetalDriver"]):
    """Metal stream = ``MTLCommandQueue``; the command buffers in flight are kept.

    :param driver: driver that created it.
    :param queue: the ``MTLCommandQueue``.
    """

    queue: Any

    def __init__(self, driver: MetalDriver, queue: Any):
        """Start without any command buffer in flight."""
        super().__init__(driver)
        self.queue = queue
        self._pending: List[Any] = []

    def submit(self, command_buffer: Any) -> None:
        """Commit a command buffer and remember it until synchronization.

        :param command_buffer: the ``MTLCommandBuffer``, whose commands are encoded.
        """
        objc_send(command_buffer, "commit")
        self._pending.append(command_buffer)

    def synchronize(self) -> None:
        """Wait for the command buffers; the first one that failed raises an error, and the next
        ones are forgotten."""
        pending, self._pending = self._pending, []
        for command_buffer in pending:
            objc_send(command_buffer, "waitUntilCompleted")
            error = objc_property(command_buffer, "error")
            if error is not None:
                description = objc_property(error, "localizedDescription")
                raise UnigpuError(f"Metal execution error: {description}")


class MetalBuffer(Buffer[MetalStream]):
    """``MTLBuffer`` in storage shared by CPU and GPU.

    :param driver: driver of the GPU.
    :param nbytes: size in bytes.
    """

    driver: MetalDriver
    handle: Any

    def __init__(self, driver: MetalDriver, nbytes: int):
        """Allocate the memory, or raise :class:`DeviceMemoryError` if it is impossible."""
        super().__init__(nbytes)
        driver.device.check_allocation(nbytes)
        self.driver = driver
        self.handle = driver.mtl_device.newBufferWithLength_options_(
            max(nbytes, MIN_ALLOCATION), STORAGE_MODE_SHARED)
        if self.handle is None:
            raise DeviceMemoryError(f"Metal could not allocate {format_bytes(nbytes)} on "
                                    f"{driver.device.name}: not enough memory")

    def host_view(self) -> np.ndarray:
        """See the useful bytes of the buffer from the host.

        :return: writable view (no copy).
        """
        return self.driver.bridge.host_view(self.handle)[:self.nbytes]

    def write(self, data: np.ndarray, stream: MetalStream) -> None:
        """Wait for all the streams, then copy the bytes in the shared memory."""
        self.driver.synchronize()
        self.host_view()[:data.size] = data

    def read(self, out: np.ndarray, stream: MetalStream) -> None:
        """Wait for all the streams, then copy the bytes from the shared memory."""
        self.driver.synchronize()
        out[:] = self.host_view()[:out.size]

    def copy_from(self, other: MetalBuffer, stream: MetalStream) -> None:
        """Wait for all the streams, then copy the bytes on the host."""
        self.driver.synchronize()
        self.host_view()[:other.nbytes] = other.host_view()[:other.nbytes]


#: Metal gives no GPU timestamp: the host timestamps the events.
MetalEvent = HostTimestampEvent["MetalDriver", MetalStream]


class MetalDriver(TranslatingDriver[MetalBuffer, MetalStream, MetalEvent]):
    """Metal driver.

    :param device: GPU of the driver.
    :param bridge: the bridge to Objective-C.
    :param translation: programs of the kernels, in Metal.
    """

    #: the bridge to Objective-C, and the ``MTLDevice``.
    bridge: ObjCBridge
    mtl_device: Any

    def __init__(self, device: MetalDevice, bridge: ObjCBridge, translation: KernelTranslation):
        """Create the command queue of the default stream."""
        super().__init__(device, translation)
        self.bridge = bridge
        self.mtl_device = device.mtl_device
        self._default = MetalStream(self, objc_send(self.mtl_device, "newCommandQueue"))

    def allocate(self, nbytes: int) -> MetalBuffer:
        """Allocate memory shared by the CPU and the GPU."""
        return MetalBuffer(self, nbytes)

    @property
    def default_stream(self) -> MetalStream:
        """Stream created with the driver."""
        return self._default

    def create_stream(self) -> MetalStream:
        """Create a stream with its own command queue."""
        return MetalStream(self, objc_send(self.mtl_device, "newCommandQueue"))

    def create_event(self, timing: bool = True) -> MetalEvent:
        """Create an event timestamped by the host."""
        return MetalEvent(self, timing)

    def _build(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """Compile the source, then create the compute pipeline of the kernel."""
        function = self._library(program, options).newFunctionWithName_(program.kernel_name)
        pipeline, error = self.bridge.new_pipeline(self.mtl_device, function)
        if pipeline is None:
            raise CompilationError(f"cannot create the Metal pipeline:\n{error or '?'}",
                                   program.source)
        return pipeline

    def _library(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """Compile the source of a program.

        :param program: translated program.
        :param options: options of the kernel (``fastmath`` only).
        :return: its ``MTLLibrary``.
        :raises CompilationError: if the Metal compiler rejects the source.
        """
        compile_options = self.bridge.compile_options()
        compile_options.setFastMathEnabled_(bool(options.fastmath))
        library, error = self.bridge.new_library(self.mtl_device, program.source,
                                                 compile_options)
        if library is None:
            raise CompilationError(f"the Metal compiler rejected the kernel:\n{error or '?'}",
                                   program.source)
        return library

    def _enqueue(self, launch: KernelLaunch, stream: MetalStream) -> None:
        """Check the limits of the pipeline, then submit a command buffer with this only kernel."""
        self._check_pipeline_limits(launch)
        command_buffer = objc_send(stream.queue, "commandBuffer")
        self._encode(objc_send(command_buffer, "computeCommandEncoder"), launch)
        stream.submit(command_buffer)

    def _encode(self, encoder: Any, launch: KernelLaunch) -> None:
        """Encode the pipeline, the arguments and the grid of a launch.

        :param encoder: ``MTLComputeCommandEncoder``, ended by this method.
        :param launch: launch to encode.
        """
        config = launch.config
        encoder.setComputePipelineState_(launch.compiled.handle)
        for argument in launch.arguments:
            self._bind(encoder, argument)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(self.bridge.size(*config.griddim),
                                                            self.bridge.size(*config.blockdim))
        objc_send(encoder, "endEncoding")

    @staticmethod
    def _bind(encoder: Any, argument: BoundArgument) -> None:
        """Bind an argument to its slot: a buffer, a size of threadgroup memory or the bytes of a
        scalar.

        :param encoder: the ``MTLComputeCommandEncoder``.
        :param argument: value and slot.
        """
        slot, value = argument.slot, argument.value
        if slot.kind is SlotKind.BUFFER:
            encoder.setBuffer_offset_atIndex_(value.handle, 0, slot.binding)
        elif slot.kind is SlotKind.DYNAMIC_SHARED:
            length = _round_up(max(value, 1), THREADGROUP_MEMORY_ALIGNMENT)
            encoder.setThreadgroupMemoryLength_atIndex_(length, slot.binding)
        else:
            data = value.tobytes()
            encoder.setBytes_length_atIndex_(data, len(data), slot.binding)

    def _check_pipeline_limits(self, launch: KernelLaunch) -> None:
        """Check a launch against the limits of its compiled kernel.

        :param launch: launch to check.
        :raises LaunchError: if it has too many threads per block, too many arguments or not
            enough threadgroup memory.
        """
        pipeline, config = launch.compiled.handle, launch.config
        limit = objc_property(pipeline, "maxTotalThreadsPerThreadgroup")
        if config.threads_per_block > limit:
            raise LaunchError(f"this kernel accepts at most {limit} threads per threadgroup "
                              f"({config.threads_per_block} requested)")
        _check_bindings(launch.arguments)
        self._check_threadgroup_memory(pipeline, config)

    def _check_threadgroup_memory(self, pipeline: Any, config: LaunchConfig) -> None:
        """Check the threadgroup memory of a launch, the static and the dynamic one together.

        :param pipeline: compiled kernel.
        :param config: parameters of the launch.
        :raises LaunchError: if it exceeds the memory of the device.
        """
        static = objc_property(pipeline, "staticThreadgroupMemoryLength")
        available = self.device.info.shared_memory_per_block
        if static + config.sharedmem > available:
            raise LaunchError(f"not enough threadgroup memory: {static} + "
                              f"{config.sharedmem} bytes requested, {available} available")


def _check_bindings(arguments: List[BoundArgument]) -> None:
    """Check the number of buffers of a launch: a scalar takes one, and an array takes one more than
    its number of dimensions.

    :param arguments: arguments bound to their slots.
    :raises LaunchError: beyond the buffers that Metal binds to a kernel.
    """
    buffers = sum(a.slot.kind is not SlotKind.DYNAMIC_SHARED for a in arguments)
    if buffers > MAX_BUFFER_BINDINGS:
        raise LaunchError(f"too many arguments for Metal: {buffers} > "
                          f"{MAX_BUFFER_BINDINGS} (each array counts as 1 + ndim)")
