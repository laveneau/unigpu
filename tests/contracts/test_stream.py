"""Contract of the streams: what the drivers, the copies and the events may expect of every
backend (Liskov substitution), checked on each realization. The drivers and the queues of the
backends are replaced by fakes whose commands complete only when waited for."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from unigpu.backends.metal.driver import MetalStream
from unigpu.backends.numba_backend.driver import NumbaStream
from unigpu.backends.opencl import OpenCLStream
from unigpu.backends.sim.driver import SimStream
from unigpu.core.streams import Stream

from unit.mocks import realizes


def driver():
    return SimpleNamespace(device=SimpleNamespace(key="gpu:1"), activated=nullcontext)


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


class StreamContract:
    """What every stream guarantees; a realization creates a stream and submits commands."""

    realization: type

    def stream(self):
        raise NotImplementedError

    def submitted(self, stream):
        """A command submitted to ``stream``."""
        raise NotImplementedError

    def test_it_is_a_stream(self):
        assert realizes(self.realization, Stream)
        assert isinstance(self.stream(), self.realization)

    def test_synchronizing_waits_for_every_command(self):
        stream = self.stream()
        commands = [self.submitted(stream), self.submitted(stream)]
        stream.synchronize()
        assert all(command.completed for command in commands)

    def test_an_empty_stream_can_be_synchronized_more_than_once(self):
        stream = self.stream()
        stream.synchronize()
        stream.synchronize()

    def test_a_block_with_the_stream_ends_once_its_commands_are_completed(self):
        stream = self.stream()
        with stream.auto_synchronize() as current:
            command = self.submitted(current)
        assert current is stream and command.completed

    def test_a_failing_block_also_waits_for_the_commands(self):
        stream = self.stream()
        with pytest.raises(KeyError), stream.auto_synchronize():
            command = self.submitted(stream)
            raise KeyError("failure")
        assert command.completed

    def test_it_names_its_device(self):
        assert "gpu:1" in repr(self.stream())


class TestSimStream(StreamContract):
    realization = SimStream

    def stream(self):
        return SimStream(driver())

    def submitted(self, stream):
        return SimpleNamespace(completed=True)


class TestOpenCLStream(StreamContract):
    realization = OpenCLStream

    def stream(self):
        return OpenCLStream(driver(), Queue())

    def submitted(self, stream):
        return stream.queue.submit()


class TestMetalStream(StreamContract):
    realization = MetalStream

    def stream(self):
        return MetalStream(driver(), Queue())

    def submitted(self, stream):
        command = Command()
        stream.submit(command)
        return command


class TestNumbaStream(StreamContract):
    realization = NumbaStream

    def stream(self):
        return NumbaStream(driver(), Queue())

    def submitted(self, stream):
        return stream.raw.submit()
