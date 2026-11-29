"""Fake libraries of the backends (PyOpenCL, numba, the queues of Metal): their commands
complete only when waited for."""

import sys
from types import SimpleNamespace

import numpy as np


class Command:
    """Command of a fake queue, completed when waited for: the launch of a kernel on
    ``griddim`` blocks of ``blockdim`` threads, with ``sharedmem`` bytes of dynamic shared
    memory and ``values`` (the arrays and the scalars)."""

    completed = False
    error = None

    def __init__(self, griddim=None, blockdim=None, sharedmem=0, values=()):
        self.griddim = griddim
        self.blockdim = blockdim
        self.sharedmem = sharedmem
        self.values = list(values)

    def computeCommandEncoder(self):
        return Encoder(self)

    def commit(self):
        """Sent to the device."""

    def waitUntilCompleted(self):
        self.completed = True


class Encoder:
    """Metal encoder: describes the launch in its command."""

    def __init__(self, command):
        self._command = command

    def setComputePipelineState_(self, pipeline):
        """The kernel to launch."""

    def setBuffer_offset_atIndex_(self, handle, offset, index):
        self._command.values.append(handle)

    def setBytes_length_atIndex_(self, data, length, index):
        self._command.values.append(int.from_bytes(data, sys.byteorder))

    def setThreadgroupMemoryLength_atIndex_(self, length, index):
        self._command.sharedmem = length

    def dispatchThreadgroups_threadsPerThreadgroup_(self, griddim, blockdim):
        self._command.griddim, self._command.blockdim = griddim, blockdim

    def endEncoding(self):
        """The launch is described."""


class Queue:
    """Fake queue: waiting for it completes its commands."""

    def __init__(self):
        self.commands = []

    def submit(self, *launch):
        self.commands.append(Command(*launch))
        return self.commands[-1]

    commandBuffer = submit

    def finish(self):
        for command in self.commands:
            command.waitUntilCompleted()

    synchronize = finish


class Marker:
    """OpenCL marker, timestamped."""

    profile = SimpleNamespace(end=1)

    def wait(self):
        """Reached at once."""


class LocalMemory:
    """OpenCL local memory of a launch."""

    def __init__(self, size):
        self.size = size


class OpenCLKernel:
    """OpenCL kernel: keeps its arguments."""

    def __init__(self, program, name):
        self.args = ()

    def get_work_group_info(self, info, device):
        return {"WORK_GROUP_SIZE": 256, "LOCAL_MEM_SIZE": 0}[info]

    def set_args(self, *args):
        self.args = args


class FakeOpenCL:
    """PyOpenCL: one fake queue per command queue."""

    Error = RuntimeError
    Kernel = OpenCLKernel
    LocalMemory = LocalMemory
    kernel_work_group_info = SimpleNamespace(WORK_GROUP_SIZE="WORK_GROUP_SIZE",
                                             LOCAL_MEM_SIZE="LOCAL_MEM_SIZE")
    command_queue_properties = SimpleNamespace(PROFILING_ENABLE=2)
    mem_flags = SimpleNamespace(READ_WRITE=1)

    @staticmethod
    def Context(devices):
        return SimpleNamespace(devices=devices)

    @staticmethod
    def CommandQueue(context, properties):
        return Queue()

    @staticmethod
    def enqueue_marker(queue):
        return Marker()

    @staticmethod
    def Buffer(context, flags, size):
        return SimpleNamespace(size=size)

    @staticmethod
    def Program(context, source):
        return SimpleNamespace(build=lambda options: "program")

    @staticmethod
    def enqueue_nd_range_kernel(queue, kernel, global_size, local_size):
        griddim = tuple(size // block for size, block in zip(global_size, local_size))
        sharedmem = sum(a.size for a in kernel.args if isinstance(a, LocalMemory))
        values = [a for a in kernel.args if not isinstance(a, LocalMemory)]
        return queue.submit(griddim, local_size, sharedmem, values)


class NumbaDispatcher:
    """Kernel compiled by numba."""

    def __getitem__(self, config):
        griddim, blockdim, queue, sharedmem = config
        return lambda *values: queue.submit(griddim, blockdim, sharedmem, values)

    def compile(self, signature):
        """Compiled for the types of ``signature``."""

    def inspect_asm(self, signature):
        return "ptx"


class FakeNumba:
    """numba module of one GPU: synchronizing finishes all its streams."""

    def __init__(self):
        self.queues = []

    def stream(self):
        self.queues.append(Queue())
        return self.queues[-1]

    default_stream = stream

    def event(self, timing=True):
        return SimpleNamespace(timing=timing)

    def device_array(self, nbytes, dtype):
        return np.zeros(nbytes, dtype)

    def synchronize(self):
        for queue in self.queues:
            queue.finish()
