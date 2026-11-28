"""OpenCL driver, devices and platforms (unit: the device and the translation are
mocked; PyOpenCL and its objects, which have no Python interface, are plain mocks)."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest

from unigpu.backends import opencl
from unigpu.backends.opencl import (FAST_MATH_OPTION, TIMESTAMP_KERNEL, MeasuredKernel,
                                    OpenCLBuffer, OpenCLDevice, OpenCLDriver, OpenCLEvent,
                                    OpenCLKernel, OpenCLPlatform, OpenCLProvider, OpenCLStream)
from unigpu.backends.translation import BuiltProgram, KernelTranslation
from unigpu.compiler import types as T
from unigpu.compiler.interface import DriverSlot, SlotKind, TranslatedProgram
from unigpu.core.device import DeviceSpecs, DeviceType
from unigpu.core.dims import Extent3
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.memory import MIN_ALLOCATION
from unigpu.core.provider import BackendUnavailableError, PlatformProvider
from unigpu.errors import CompilationError, LaunchError, UnigpuError

from ..mocks import mock_of, realizes

INFO = DeviceSpecs(name="gpu", vendor="vendor", device_type=DeviceType.GPU, compute_units=8,
                   max_threads_per_block=1024, max_block_dims=Extent3(1024, 1024, 64),
                   shared_memory_per_block=1000, global_memory=0, supports_float64=True)


class Error(Exception):
    """``pyopencl.Error``."""


@pytest.fixture
def cl():
    module = Mock(name="pyopencl")
    module.Error = Error
    module.enqueue_marker.return_value.profile.end = 10
    return module


@pytest.fixture
def translation():
    return mock_of(KernelTranslation)


@pytest.fixture
def device():
    return mock_of(OpenCLDevice, cl_device="cl device", info=INFO)


@pytest.fixture
def driver(device, cl, translation):
    return OpenCLDriver(device, cl, translation)


def test_the_kernels_realize_their_interface():
    assert realizes(MeasuredKernel, OpenCLKernel)


def test_the_driver_has_a_context_and_a_profiled_default_queue(driver, cl):
    cl.Context.assert_called_once_with(["cl device"])
    cl.CommandQueue.assert_called_once_with(
        cl.Context.return_value, properties=cl.command_queue_properties.PROFILING_ENABLE)
    assert driver.default_stream.queue is cl.CommandQueue.return_value


def test_a_stream_of_the_user_has_its_own_queue(driver, cl):
    queue = cl.CommandQueue.return_value = Mock(name="queue")
    stream = driver.create_stream()
    assert isinstance(stream, OpenCLStream) and stream.queue is queue
    driver.synchronize()
    queue.finish.assert_called_once_with()


def test_a_stream_waits_for_its_queue(driver, cl):
    driver.default_stream.synchronize()
    cl.CommandQueue.return_value.finish.assert_called_once_with()


def test_the_timestamps_are_markers_where_the_driver_timestamps_them(driver, cl):
    assert driver.enqueue_timestamp("queue") is cl.enqueue_marker.return_value
    cl.enqueue_marker.assert_called_with("queue")


@pytest.mark.parametrize("end", [0, Error("PROFILING_INFO_NOT_AVAILABLE")])
def test_the_timestamps_are_empty_kernels_elsewhere(device, cl, translation, end):
    marker = cl.enqueue_marker.return_value
    if isinstance(end, Exception):
        type(marker).profile = PropertyMock(side_effect=end)
    else:
        marker.profile.end = end
    driver = OpenCLDriver(device, cl, translation)
    driver.enqueue_timestamp("queue")
    driver.enqueue_timestamp("queue")
    cl.Program.assert_called_once_with(cl.Context.return_value, TIMESTAMP_KERNEL)
    cl.Kernel.assert_called_once_with(cl.Program.return_value.build.return_value, "_ug_timestamp")
    cl.enqueue_nd_range_kernel.assert_called_with("queue", cl.Kernel.return_value, (1,), (1,))


@pytest.fixture
def event(driver):
    return driver.create_event()


def test_an_event_not_recorded_is_neither_done_nor_timestamped(event):
    event.synchronize()
    event.wait()
    assert event.query() is False and isinstance(event, OpenCLEvent)
    with pytest.raises(UnigpuError, match="event not recorded"):
        event.timestamp_ns()


def test_a_recorded_event_is_a_timestamped_command(event, driver, cl):
    event.record()
    marker = cl.enqueue_marker.return_value
    marker.profile.end = 1234
    marker.command_execution_status = cl.command_execution_status.COMPLETE
    assert event.query() is True and event.timestamp_ns() == 1234
    event.synchronize()
    marker.wait.assert_called_with()
    event.wait()
    cl.enqueue_barrier.assert_called_once_with(driver.default_stream.queue, wait_for=[marker])


def test_a_buffer_is_allocated_in_the_context(driver, cl, device):
    buffer = driver.allocate(0)
    assert isinstance(buffer, OpenCLBuffer) and buffer.handle is cl.Buffer.return_value
    cl.Buffer.assert_called_once_with(cl.Context.return_value, cl.mem_flags.READ_WRITE,
                                      size=MIN_ALLOCATION)
    device.check_allocation.assert_called_once_with(0)


def test_the_copies_are_enqueued_on_their_stream(driver, cl):
    cl.Buffer.side_effect = ["first", "second"]
    first, second = driver.allocate(8), driver.allocate(8)
    stream, data = driver.default_stream, np.zeros(2)
    first.write(data, stream)
    second.copy_from(first, stream)
    second.read(data, stream)
    queue = stream.queue
    assert [c.args for c in cl.enqueue_copy.call_args_list] == [
        (queue, "first", data), (queue, "second", "first"), (queue, data, "second")]
    assert cl.enqueue_copy.call_args_list[1].kwargs == {"byte_count": 8}


def launched(driver, cl, translation, slots=(), args=(), fastmath=False, **config):
    """Launch a kernel of ``slots`` with ``args``."""
    program = mock_of(TranslatedProgram, kernel_name="k", source="src", slots=tuple(slots))
    translation.compiled.side_effect = lambda kernel, arguments, build: BuiltProgram(
        program, build(program))
    settings = {"griddim": Extent3(4, 2, 1), "blockdim": Extent3(32, 1, 1), "stream": 0,
                "sharedmem": 0, "threads_per_block": 32, **config}
    driver.launch(mock_of(KernelSpec, options=Mock(fastmath=fastmath)),
                  mock_of(LaunchConfig, **settings), list(args))
    return cl.Kernel.return_value


@pytest.fixture
def limits(cl):
    """Work-group size and static local memory of the kernels."""
    sizes = {"size": 256, "local": 0}
    info = cl.kernel_work_group_info
    info.WORK_GROUP_SIZE, info.LOCAL_MEM_SIZE = "size", "local"
    cl.Kernel.return_value.get_work_group_info.side_effect = lambda name, device: sizes[name]
    return sizes


@pytest.mark.parametrize("fastmath, options", [(True, [FAST_MATH_OPTION]), (False, [])])
def test_a_kernel_is_built_with_its_options(driver, cl, translation, limits, fastmath, options):
    launched(driver, cl, translation, fastmath=fastmath)
    cl.Program.assert_called_with(cl.Context.return_value, "src")
    cl.Program.return_value.build.assert_called_with(options=options)
    cl.Kernel.assert_called_with(cl.Program.return_value.build.return_value, "k")


def test_a_kernel_refused_by_the_compiler_is_a_compilation_error(driver, cl, translation):
    cl.Program.return_value.build.side_effect = Error("syntax error")
    with pytest.raises(CompilationError, match="rejected the kernel:\nsyntax error"):
        launched(driver, cl, translation)


def test_the_launch_sets_the_arguments_then_enqueues_the_grid(driver, cl, translation, limits):
    array = SimpleNamespace(buffer=SimpleNamespace(handle="handle"))
    slots = [DriverSlot(SlotKind.BUFFER, 0, arg_index=0),
             DriverSlot(SlotKind.SCALAR, 1, arg_index=1, dtype=np.dtype(np.int32)),
             DriverSlot(SlotKind.DYNAMIC_SHARED, 2)]
    kernel = launched(driver, cl, translation, slots, (array, 7))
    kernel.set_args.assert_called_once_with("handle", np.int32(7), cl.LocalMemory.return_value)
    cl.LocalMemory.assert_called_once_with(1)
    cl.enqueue_nd_range_kernel.assert_called_with(driver.default_stream.queue, kernel,
                                                  (128, 2, 1), (32, 1, 1))


def test_a_block_larger_than_the_kernel_allows_is_refused(driver, cl, translation, limits):
    limits["size"] = 64
    with pytest.raises(LaunchError, match=r"at most 64 threads per block on .* \(128 requested"):
        launched(driver, cl, translation, threads_per_block=128)


def test_the_shared_memory_is_limited(driver, cl, translation, limits):
    limits["local"] = 900
    with pytest.raises(LaunchError, match=r"900 \+ 200 bytes requested, 1000 available"):
        launched(driver, cl, translation, sharedmem=200)


def cl_device(device_type=1, extensions="cl_khr_fp64", sizes=(1024, 512, 64)):
    """``pyopencl.Device`` of the given characteristics."""
    return SimpleNamespace(
        name=" GPU ", vendor=" Vendor ", type=device_type, max_compute_units=8,
        max_work_group_size=1024, max_work_item_sizes=list(sizes), local_mem_size=65536,
        global_mem_size=1 << 30, extensions=extensions, version=" OpenCL 3.0 ",
        driver_version=" 1.2 ", max_mem_alloc_size=1 << 28)


@pytest.fixture
def types_of(cl):
    cl.device_type = SimpleNamespace(GPU=1, ACCELERATOR=2, CPU=4)
    return cl


@pytest.mark.parametrize("flags, device_type", [(1, DeviceType.GPU), (2, DeviceType.ACCELERATOR),
                                                (4, DeviceType.CPU), (8, DeviceType.ACCELERATOR)])
def test_the_type_of_a_device_is_read_from_its_flags(types_of, flags, device_type):
    assert opencl.device_info(types_of, cl_device(flags)).device_type is device_type


def test_the_characteristics_of_a_device_are_read_from_pyopencl(types_of):
    info = opencl.device_info(types_of, cl_device(sizes=(256,)))
    assert (info.name, info.vendor, info.max_block_dims) == ("GPU", "Vendor", (256, 1, 1))
    assert info.driver_version == "OpenCL 3.0 — driver 1.2" and info.supports_float64
    assert (info.shared_memory_per_block, info.max_allocation) == (65536, 1 << 28)


def platform_of(cl, *devices):
    """Platform of PyOpenCL holding ``devices``."""
    return SimpleNamespace(name=" POCL ", vendor=" pocl ", version=" 3.0 ",
                           get_devices=lambda: list(devices))


@pytest.mark.parametrize("extensions, default_float", [("cl_khr_fp64", T.FLOAT64),
                                                       ("", T.FLOAT32)])
def test_a_device_drives_opencl_in_its_dialect(types_of, monkeypatch, extensions, default_float):
    monkeypatch.setattr(opencl, "translation_in", lambda dialect: ("in", dialect))
    monkeypatch.setattr(opencl, "OpenCLDriver", lambda *parts: parts)
    platform = OpenCLPlatform(types_of, 2, platform_of(types_of, cl_device(extensions=extensions)))
    (device,) = platform.get_devices()
    used_device, used_cl, (_, dialect) = device.create_driver()
    assert (used_device, used_cl, device.cl_device.name) == (device, types_of, " GPU ")
    assert dialect.default_float == default_float
    assert (platform.name, platform.index) == ("POCL", 2)


def test_the_provider_gives_every_platform_of_pyopencl(types_of):
    types_of.get_platforms.return_value = [platform_of(types_of), platform_of(types_of)]
    platforms = OpenCLProvider(lambda: types_of).get_platforms()
    assert issubclass(OpenCLProvider, PlatformProvider) and [p.index for p in platforms] == [0, 1]


def test_without_driver_opencl_is_unavailable(cl):
    cl.get_platforms.side_effect = Error("PLATFORM_NOT_FOUND_KHR")
    provider = OpenCLProvider(lambda: cl)
    assert provider.get_platforms() == []
    assert provider.unavailable_reason == "no OpenCL driver installed (PLATFORM_NOT_FOUND_KHR)"


def test_pyopencl_is_imported_when_installed(monkeypatch):
    module = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pyopencl", module)
    assert opencl.import_pyopencl() is module


def test_without_pyopencl_opencl_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", None)
    with pytest.raises(BackendUnavailableError, match="pip install pyopencl"):
        opencl.import_pyopencl()
