"""Fake libraries of the backends (PyOpenCL, numba, the queues of Metal): their commands
complete only when waited for."""

from types import SimpleNamespace

import numpy as np


class Command:
    """Command of a fake queue, completed when waited for."""

    completed = False
    error = None

    def commit(self):
        """Sent to the device."""

    def waitUntilCompleted(self):
        self.completed = True


class Queue:
    """Fake queue: waiting for it completes its commands."""

    def __init__(self):
        self.commands = []

    def submit(self):
        self.commands.append(Command())
        return self.commands[-1]

    def finish(self):
        for command in self.commands:
            command.waitUntilCompleted()

    synchronize = finish


class Marker:
    """OpenCL marker, timestamped."""

    profile = SimpleNamespace(end=1)

    def wait(self):
        """Reached at once."""


class FakeOpenCL:
    """PyOpenCL: one fake queue per command queue."""

    Error = RuntimeError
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
