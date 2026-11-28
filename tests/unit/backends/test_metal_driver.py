"""Metal driver (unit: the device, the Objective-C bridge and its messages, the translation,
the binding of the arguments and the streams, buffers and events that it makes are mocked;
the Objective-C objects, which have no Python interface, are plain mocks)."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest

from unigpu.backends import translated
from unigpu.backends.metal import driver as metal_driver
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import (MAX_BUFFER_BINDINGS, MetalBuffer, MetalDevice,
                                          MetalDriver, MetalStream)
from unigpu.backends.translated import BoundArgument, KernelLaunch
from unigpu.backends.translation import CompiledProgram, KernelTranslation
from unigpu.compiler.interface import ParamSlot, SlotKind, TranslatedProgram
from unigpu.core.device import DeviceInfo
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.streams import HostTimestampEvent
from unigpu.errors import CompilationError, LaunchError

from ..dims_doubles import dims
from ..mocks import mock_of, patched
from .metal_doubles import patched_messages


@pytest.fixture(autouse=True)
def messages(monkeypatch):
    patched_messages(monkeypatch)


@pytest.fixture
def mtl_device():
    return Mock(name="MTLDevice")


@pytest.fixture
def bridge():
    bridge = mock_of(ObjCBridge)
    bridge.size.side_effect = lambda *size: size
    bridge.new_library.return_value = (Mock(name="MTLLibrary"), None)
    bridge.new_pipeline.return_value = (pipeline(), None)
    return bridge


def pipeline(threads=256, static=0):
    state = Mock(name="MTLComputePipelineState")
    state.maxTotalThreadsPerThreadgroup.return_value = threads
    state.staticThreadgroupMemoryLength.return_value = static
    return state


@pytest.fixture
def translation():
    return mock_of(KernelTranslation)


@pytest.fixture
def made(monkeypatch):
    """The streams, the buffers and the events that the driver makes are mocks."""
    event = create_autospec(HostTimestampEvent)
    monkeypatch.setattr(metal_driver, "MetalEvent", event)
    return SimpleNamespace(
        stream=patched(monkeypatch, metal_driver, "MetalStream",
                       side_effect=lambda driver, queue: mock_of(MetalStream, queue=queue)),
        buffer=patched(monkeypatch, metal_driver, "MetalBuffer"), event=event)


@pytest.fixture
def driver(mtl_device, bridge, translation, made):
    device = mock_of(MetalDevice, mtl_device=mtl_device,
                     info=mock_of(DeviceInfo, shared_memory_per_block=1000))
    return MetalDriver(device, bridge, translation)


def test_the_default_stream_is_a_command_queue_of_the_device(driver, mtl_device, made):
    assert driver.default_stream.queue is mtl_device.newCommandQueue.return_value
    made.stream.assert_called_once_with(driver, mtl_device.newCommandQueue.return_value)


def test_a_stream_of_the_user_has_its_own_queue_and_is_synchronized_with_the_driver(
        driver, mtl_device):
    mtl_device.newCommandQueue.return_value = "queue"
    stream = driver.create_stream()
    assert stream.queue == "queue"
    driver.synchronize()
    stream.synchronize.assert_called_once_with()


def test_the_events_and_the_buffers_are_those_of_the_driver(driver, made):
    assert driver.create_event(timing=False) is made.event.return_value
    made.event.assert_called_once_with(driver, False)
    assert driver.allocate(8) is made.buffer.return_value
    made.buffer.assert_called_once_with(driver, 8)


def argument(kind, value, binding=0):
    """Mock of the value bound to the slot of ``kind`` at ``binding``."""
    return mock_of(BoundArgument, slot=mock_of(ParamSlot, kind=kind, binding=binding),
                   value=value)


@pytest.fixture
def bound(monkeypatch):
    """The arguments bound by the translating driver are those that the test sets."""
    arguments = []
    patched(monkeypatch, translated, "bind_arguments", return_value=arguments)
    patched(monkeypatch, translated, "BoundLaunch",
            side_effect=lambda compiled, config, values: mock_of(
                KernelLaunch, compiled=compiled, config=config, arguments=values))
    return arguments


def launched(driver, translation, **config):
    """Launch a kernel; the encoder of its command buffer."""
    program = mock_of(TranslatedProgram, kernel_name="k", source="src", slots=())
    translation.compiled.side_effect = lambda kernel, arguments, build: mock_of(
        CompiledProgram, program=program, handle=build(program))
    settings = {"griddim": dims(4, 1, 1), "blockdim": dims(32, 1, 1), "stream": 0,
                "sharedmem": 0, "threads_per_block": 32, **config}
    driver.launch(mock_of(KernelSpec, options=Mock(fastmath=True)),
                  mock_of(LaunchConfig, **settings), [])
    command_buffer = driver.default_stream.queue.commandBuffer.return_value
    return command_buffer.computeCommandEncoder.return_value


def test_a_kernel_is_compiled_then_its_pipeline_is_created(driver, translation, bridge,
                                                           mtl_device, bound):
    launched(driver, translation)
    options = bridge.compile_options.return_value
    options.setFastMathEnabled_.assert_called_once_with(True)
    bridge.new_library.assert_called_once_with(mtl_device, "src", options)
    library = bridge.new_library.return_value[0]
    library.newFunctionWithName_.assert_called_once_with("k")
    bridge.new_pipeline.assert_called_once_with(mtl_device,
                                                library.newFunctionWithName_.return_value)


@pytest.mark.parametrize("failing, message", [
    ("new_library", "the Metal compiler rejected the kernel:\nsyntax"),
    ("new_pipeline", "cannot create the Metal pipeline:\n\\?"),
])
def test_a_kernel_refused_by_metal_is_a_compilation_error(driver, translation, bridge, bound,
                                                          failing, message):
    getattr(bridge, failing).return_value = (None, "syntax" if failing == "new_library" else None)
    with pytest.raises(CompilationError, match=message):
        launched(driver, translation)


def test_the_launch_encodes_the_pipeline_the_arguments_and_the_grid(driver, translation,
                                                                    bridge, bound):
    bound.extend([argument(SlotKind.BUFFER, mock_of(MetalBuffer, handle="handle"), 0),
                  argument(SlotKind.SCALAR, np.int32(7), 1),
                  argument(SlotKind.DYNAMIC_SHARED, 20, 0)])
    encoder = launched(driver, translation, sharedmem=20)
    encoder.setComputePipelineState_.assert_called_once_with(bridge.new_pipeline.return_value[0])
    encoder.setBuffer_offset_atIndex_.assert_called_once_with("handle", 0, 0)
    encoder.setBytes_length_atIndex_.assert_called_once_with(np.int32(7).tobytes(), 4, 1)
    encoder.setThreadgroupMemoryLength_atIndex_.assert_called_once_with(32, 0)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_.assert_called_once_with((4, 1, 1),
                                                                                (32, 1, 1))
    encoder.endEncoding.assert_called_once_with()
    command_buffer = driver.default_stream.queue.commandBuffer.return_value
    driver.default_stream.submit.assert_called_once_with(command_buffer)


def test_a_block_larger_than_the_pipeline_allows_is_refused(driver, translation, bridge, bound):
    bridge.new_pipeline.return_value = (pipeline(threads=64), None)
    with pytest.raises(LaunchError, match=r"at most 64 threads per threadgroup \(128 requested"):
        launched(driver, translation, threads_per_block=128)


def test_the_threadgroup_memory_is_limited(driver, translation, bridge, bound):
    bridge.new_pipeline.return_value = (pipeline(static=900), None)
    with pytest.raises(LaunchError, match=r"900 \+ 200 bytes requested, 1000 available"):
        launched(driver, translation, sharedmem=200)


def test_metal_binds_a_limited_number_of_buffers(driver, translation, bound):
    bound.extend(argument(SlotKind.SCALAR, np.int32(1), i) for i in range(MAX_BUFFER_BINDINGS + 1))
    with pytest.raises(LaunchError, match="too many arguments for Metal: 32 > 31"):
        launched(driver, translation)
