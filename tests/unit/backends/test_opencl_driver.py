"""OpenCL driver (unit: the device, the translation, the binding of the arguments and the
streams, events, buffers and measured kernels that it makes are mocked; PyOpenCL and its
objects, which have no Python interface, are plain mocks)."""

from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest

from unigpu.backends import opencl, translated
from unigpu.backends.opencl import (FAST_MATH_OPTION, TIMESTAMP_KERNEL, OpenCLBuffer,
                                    OpenCLDevice, OpenCLDriver, OpenCLEvent, OpenCLKernel,
                                    OpenCLStream)
from unigpu.backends.translated import BoundArgument, KernelLaunch
from unigpu.backends.translation import CompiledProgram, KernelTranslation
from unigpu.compiler.interface import ParamSlot, SlotKind, TranslatedProgram
from unigpu.core.device import DeviceInfo
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.errors import CompilationError, LaunchError

from ..dims_doubles import dims
from ..mocks import mock_of, patched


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
    return mock_of(OpenCLDevice, cl_device="cl device", name="gpu",
                   info=mock_of(DeviceInfo, shared_memory_per_block=1000))


@pytest.fixture
def made(monkeypatch):
    """The streams, the events, the buffers and the measured kernels are mocks."""
    def kernel(handle, max_threads, static_shared):
        return mock_of(OpenCLKernel, kernel=handle, max_threads=max_threads,
                       static_shared=static_shared)
    return SimpleNamespace(
        stream=patched(monkeypatch, opencl, "OpenCLStream",
                       side_effect=lambda driver, queue: mock_of(OpenCLStream, queue=queue)),
        event=patched(monkeypatch, opencl, "OpenCLEvent"),
        buffer=patched(monkeypatch, opencl, "OpenCLBuffer"),
        kernel=patched(monkeypatch, opencl, "MeasuredKernel", side_effect=kernel))


@pytest.fixture
def driver(device, cl, translation, made):
    return OpenCLDriver(device, cl, translation)


def test_the_driver_has_a_context_and_a_profiled_default_queue(driver, cl, made):
    cl.Context.assert_called_once_with(["cl device"])
    cl.CommandQueue.assert_called_once_with(
        cl.Context.return_value, properties=cl.command_queue_properties.PROFILING_ENABLE)
    assert driver.default_stream.queue is cl.CommandQueue.return_value
    made.stream.assert_called_once_with(driver, cl.CommandQueue.return_value)


def test_a_stream_of_the_user_has_its_own_queue(driver,
                                                                                      cl):
    queue = cl.CommandQueue.return_value = Mock(name="queue")
    stream = driver.create_stream()
    assert stream.queue is queue


def test_the_events_and_the_buffers_are_those_of_the_driver(driver, made):
    assert driver.create_event(timing=False) is made.event.return_value
    made.event.assert_called_once_with(driver, False)
    assert driver.allocate(8) is made.buffer.return_value
    made.buffer.assert_called_once_with(driver, 8)


def test_the_timestamps_are_markers_where_the_driver_timestamps_them(driver, cl):
    assert driver.enqueue_timestamp("queue") is cl.enqueue_marker.return_value
    cl.enqueue_marker.assert_called_with("queue")


@pytest.mark.parametrize("end", [0, Error("PROFILING_INFO_NOT_AVAILABLE")])
def test_the_timestamps_are_empty_kernels_elsewhere(device, cl, translation, made, end):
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


def argument(kind, value):
    """Mock of the value bound to a slot of ``kind``."""
    return mock_of(BoundArgument, slot=mock_of(ParamSlot, kind=kind), value=value)


@pytest.fixture
def bound(monkeypatch):
    """The arguments bound by the translating driver are those that the test sets."""
    arguments = []
    patched(monkeypatch, translated, "bind_arguments", return_value=arguments)
    patched(monkeypatch, translated, "BoundLaunch",
            side_effect=lambda compiled, config, values: mock_of(
                KernelLaunch, compiled=compiled, config=config, arguments=values))
    return arguments


def launched(driver, cl, translation, fastmath=False, **config):
    """Launch a kernel, whose program needs the option ``-program``."""
    program = mock_of(TranslatedProgram, kernel_name="k", source="src", slots=(),
                      build_options=("-program",))
    translation.compiled.side_effect = lambda kernel, arguments, build: mock_of(
        CompiledProgram, program=program, handle=build(program))
    settings = {"griddim": dims(4, 2, 1), "blockdim": dims(32, 1, 1), "stream": 0,
                "sharedmem": 0, "threads_per_block": 32, **config}
    driver.launch(mock_of(KernelSpec, options=Mock(fastmath=fastmath)),
                  mock_of(LaunchConfig, **settings), [])
    return cl.Kernel.return_value


@pytest.fixture
def limits(cl, bound):
    """Work-group size and static local memory of the kernels."""
    sizes = {"size": 256, "local": 0}
    info = cl.kernel_work_group_info
    info.WORK_GROUP_SIZE, info.LOCAL_MEM_SIZE = "size", "local"
    cl.Kernel.return_value.get_work_group_info.side_effect = lambda name, device: sizes[name]
    return sizes


@pytest.mark.parametrize("fastmath, options", [
    (True, ["-program", FAST_MATH_OPTION]), (False, ["-program"])])
def test_a_kernel_is_built_with_its_options(driver, cl, translation, limits, made, fastmath,
                                            options):
    launched(driver, cl, translation, fastmath=fastmath)
    cl.Program.assert_called_with(cl.Context.return_value, "src")
    cl.Program.return_value.build.assert_called_with(options=options)
    cl.Kernel.assert_called_with(cl.Program.return_value.build.return_value, "k")
    made.kernel.assert_called_once_with(cl.Kernel.return_value, 256, 0)


def test_a_kernel_refused_by_the_compiler_is_a_compilation_error(driver, cl, translation,
                                                                 bound):
    cl.Program.return_value.build.side_effect = Error("syntax error")
    with pytest.raises(CompilationError, match="rejected the kernel:\nsyntax error"):
        launched(driver, cl, translation)


def test_the_launch_sets_the_arguments_then_enqueues_the_grid(driver, cl, translation, limits,
                                                              bound):
    bound.extend([argument(SlotKind.BUFFER, mock_of(OpenCLBuffer, handle="handle")),
                  argument(SlotKind.SCALAR, np.int32(7)),
                  argument(SlotKind.DYNAMIC_SHARED, 0)])
    kernel = launched(driver, cl, translation)
    kernel.set_args.assert_called_once_with("handle", np.int32(7), cl.LocalMemory.return_value)
    cl.LocalMemory.assert_called_once_with(1)
    cl.enqueue_nd_range_kernel.assert_called_with(driver.default_stream.queue, kernel,
                                                  (128, 2, 1), (32, 1, 1))


def test_a_block_larger_than_the_kernel_allows_is_refused(driver, cl, translation, limits):
    limits["size"] = 64
    with pytest.raises(LaunchError, match=r"at most 64 threads per block on gpu \(128 requested"):
        launched(driver, cl, translation, threads_per_block=128)


def test_the_shared_memory_is_limited(driver, cl, translation, limits):
    limits["local"] = 900
    with pytest.raises(LaunchError, match=r"900 \+ 200 bytes requested, 1000 available"):
        launched(driver, cl, translation, sharedmem=200)


def test_the_events_are_opencl_events():
    assert issubclass(OpenCLEvent, opencl.TimestampEvent)
