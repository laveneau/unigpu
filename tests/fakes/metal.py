"""Fake ``Metal`` module (PyObjC) to test the Metal backend without a Mac.

It records the calls made by the driver. Compilation is simulated: the
source is remembered and can be checked separately.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np

MTLResourceStorageModeShared = 0


def MTLSizeMake(width, height, depth):
    return SimpleNamespace(width=width, height=height, depth=depth)


class FakeError:
    def __init__(self, message: str):
        self._message = message

    def localizedDescription(self):
        return self._message


class FakeContents:
    def __init__(self, storage: bytearray):
        self._storage = storage

    def as_buffer(self, length: int):
        return memoryview(self._storage)[:length]


class FakeBuffer:
    def __init__(self, length: int):
        self._storage = bytearray(length)

    def contents(self):
        return FakeContents(self._storage)

    def length(self):
        return len(self._storage)

    def as_array(self, dtype) -> np.ndarray:
        return np.frombuffer(self._storage, dtype=dtype)


class FakeEncoder:
    def __init__(self, log: List[Any]):
        self.log = log

    def setComputePipelineState_(self, pipeline):
        self.log.append(("pipeline", pipeline))

    def setBuffer_offset_atIndex_(self, buffer, offset, index):
        self.log.append(("buffer", index, buffer))

    def setBytes_length_atIndex_(self, data, length, index):
        self.log.append(("bytes", index, bytes(data), length))

    def setThreadgroupMemoryLength_atIndex_(self, length, index):
        self.log.append(("threadgroup", index, length))

    def dispatchThreadgroups_threadsPerThreadgroup_(self, groups, threads):
        self.log.append(("dispatch", (groups.width, groups.height, groups.depth),
                         (threads.width, threads.height, threads.depth)))

    def endEncoding(self):
        self.log.append(("end",))


class FakeCommandBuffer:
    def __init__(self, queue: FakeQueue):
        self.queue = queue
        self.committed = False
        self.completed = False
        self.failure: Optional[str] = queue.device.execution_failure

    def computeCommandEncoder(self):
        return FakeEncoder(self.queue.device.log)

    def commit(self):
        self.committed = True

    def waitUntilCompleted(self):
        self.completed = True

    def error(self):
        return FakeError(self.failure) if self.failure else None


class FakeQueue:
    def __init__(self, device: FakeMTLDevice):
        self.device = device
        self.command_buffers: List[FakeCommandBuffer] = []

    def commandBuffer(self):
        command_buffer = FakeCommandBuffer(self)
        self.command_buffers.append(command_buffer)
        return command_buffer


class FakePipeline:
    def __init__(self, function: FakeFunction, max_threads: int, static_memory: int):
        self.function = function
        self._max_threads = max_threads
        self._static_memory = static_memory

    def maxTotalThreadsPerThreadgroup(self):
        return self._max_threads

    def staticThreadgroupMemoryLength(self):
        return self._static_memory


class FakeFunction:
    def __init__(self, library: FakeLibrary, name: str):
        self.library = library
        self.name = name


class FakeLibrary:
    def __init__(self, source: str):
        self.source = source

    def newFunctionWithName_(self, name):
        return FakeFunction(self, name)


class FakeCompileOptions:
    def __init__(self):
        self.fast_math = None

    @classmethod
    def new(cls):
        return cls()

    def setFastMathEnabled_(self, value):
        self.fast_math = value


class FakeMTLDevice:
    """Fake Metal GPU; ``compile_error`` / ``pipeline_error`` simulate failures."""

    def __init__(self, name: str = "Apple M-Test", *, max_threads: int = 1024,
                 threadgroup_memory: int = 32768):
        self._name = name
        self._max_threads = max_threads
        self._threadgroup_memory = threadgroup_memory
        self.log: List[Any] = []
        self.compiled: List[str] = []
        self.compile_options: List[FakeCompileOptions] = []
        self.compile_error: Optional[str] = None
        self.pipeline_error: Optional[str] = None
        self.execution_failure: Optional[str] = None
        self.pipeline_max_threads = max_threads
        self.pipeline_static_memory = 0
        self.queues: List[FakeQueue] = []

    def name(self):
        return self._name

    def maxThreadsPerThreadgroup(self):
        return MTLSizeMake(self._max_threads, self._max_threads, 64)

    def maxThreadgroupMemoryLength(self):
        return self._threadgroup_memory

    def recommendedMaxWorkingSetSize(self):
        return 8 << 30

    def maxBufferLength(self):
        return 4 << 30

    def newCommandQueue(self):
        queue = FakeQueue(self)
        self.queues.append(queue)
        return queue

    def newBufferWithLength_options_(self, length, options):
        return FakeBuffer(length)

    def newLibraryWithSource_options_error_(self, source, options, error):
        self.compiled.append(source)
        self.compile_options.append(options)
        if self.compile_error:
            return None, FakeError(self.compile_error)
        return FakeLibrary(source), None

    def newComputePipelineStateWithFunction_error_(self, function, error):
        if self.pipeline_error:
            return None, FakeError(self.pipeline_error)
        return FakePipeline(function, self.pipeline_max_threads,
                            self.pipeline_static_memory), None


class FakeMetalModule(SimpleNamespace):
    """Fake ``Metal`` module exposing the given devices."""

    def __init__(self, devices: List[FakeMTLDevice], *, copy_all: bool = True):
        super().__init__(MTLResourceStorageModeShared=MTLResourceStorageModeShared,
                         MTLSizeMake=MTLSizeMake, MTLCompileOptions=FakeCompileOptions)
        self.devices = devices
        if copy_all:
            self.MTLCopyAllDevices = lambda: list(devices)

    def MTLCreateSystemDefaultDevice(self):
        return self.devices[0] if self.devices else None
