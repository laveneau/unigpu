"""Contract of the device buffers: what the device arrays may expect of every backend
(Liskov substitution), checked on each realization. The libraries of the backends are
replaced by fakes that keep the bytes of their memory areas."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal.driver import MetalBuffer
from unigpu.backends.numba_backend.driver import NumbaBuffer
from unigpu.backends.opencl import OpenCLBuffer
from unigpu.backends.sim.driver import SimBuffer
from unigpu.core.memory import Buffer

from unit.mocks import realizes

SIZE = 16


def data(nbytes, start=1):
    return np.arange(start, start + nbytes, dtype=np.uint8)


class Area:
    """Memory area of a fake library."""

    def __init__(self, nbytes):
        self.data = np.zeros(nbytes, np.uint8)


class BufferContract:
    """What every buffer guarantees; a realization creates its buffers and a stream."""

    realization: type

    def buffer(self, nbytes):
        raise NotImplementedError

    stream = None

    def written(self, values, nbytes=SIZE):
        buffer = self.buffer(nbytes)
        buffer.write(values, self.stream)
        return buffer

    def contents(self, buffer, nbytes=SIZE):
        out = np.zeros(nbytes, np.uint8)
        buffer.read(out, self.stream)
        return out

    def test_it_is_a_buffer(self):
        assert realizes(self.realization, Buffer)
        assert isinstance(self.buffer(SIZE), self.realization)

    @pytest.mark.parametrize("nbytes", [0, 1, SIZE])
    def test_it_has_the_size_asked_for(self, nbytes):
        assert self.buffer(nbytes).nbytes == nbytes

    def test_the_bytes_written_are_read_back(self):
        assert (self.contents(self.written(data(SIZE))) == data(SIZE)).all()

    def test_a_shorter_write_changes_only_the_first_bytes(self):
        buffer = self.written(data(SIZE))
        buffer.write(data(4, start=100), self.stream)
        assert (self.contents(buffer) == np.concatenate([data(4, 100), data(SIZE)[4:]])).all()

    def test_a_shorter_read_gives_the_first_bytes(self):
        assert (self.contents(self.written(data(SIZE)), 4) == data(4)).all()

    def test_a_buffer_copies_the_bytes_of_another(self):
        target = self.written(data(SIZE))
        target.copy_from(self.written(data(4, start=100), nbytes=4), self.stream)
        assert (self.contents(target) == np.concatenate([data(4, 100), data(SIZE)[4:]])).all()


class TestSimBuffer(BufferContract):
    realization = SimBuffer

    def buffer(self, nbytes):
        return SimBuffer(nbytes)


class FakeOpenCL:
    """PyOpenCL: ``enqueue_copy`` copies the bytes of the smaller side."""

    mem_flags = SimpleNamespace(READ_WRITE=1)

    @staticmethod
    def Buffer(context, flags, size):
        return Area(size)

    @staticmethod
    def enqueue_copy(queue, dest, src, byte_count=None):
        source, target = (a.data if isinstance(a, Area) else a for a in (src, dest))
        count = min(source.size, target.size) if byte_count is None else byte_count
        target[:count] = source[:count]


class TestOpenCLBuffer(BufferContract):
    realization = OpenCLBuffer
    stream = SimpleNamespace(queue="queue")

    def buffer(self, nbytes):
        driver = SimpleNamespace(cl=FakeOpenCL, context="context", order_with_default_stream=Mock(),
                                 device=SimpleNamespace(check_allocation=Mock()))
        return OpenCLBuffer(driver, nbytes)


class TestMetalBuffer(BufferContract):
    realization = MetalBuffer

    def buffer(self, nbytes):
        device = SimpleNamespace(newBufferWithLength_options_=lambda length, mode: Area(length))
        driver = SimpleNamespace(mtl_device=device, synchronize=Mock(),
                                 bridge=SimpleNamespace(host_view=lambda handle: handle.data),
                                 device=SimpleNamespace(check_allocation=Mock()))
        return MetalBuffer(driver, nbytes)


class NumbaArea:
    """Device array of numba, of bytes: its slices are views."""

    def __init__(self, data):
        self.data, self.size = data, data.size

    def __getitem__(self, key):
        return NumbaArea(self.data[key])

    def copy_to_device(self, source, stream=0):
        self.data[:] = source.data if isinstance(source, NumbaArea) else source

    def copy_to_host(self, out, stream=0):
        out[:] = self.data


class TestNumbaBuffer(BufferContract):
    realization = NumbaBuffer
    stream = SimpleNamespace(raw="stream")

    def buffer(self, nbytes):
        return NumbaBuffer(NumbaArea(np.zeros(nbytes, np.uint8)), nullcontext)
