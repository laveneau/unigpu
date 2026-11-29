"""Simulator: checked arrays, barrier, execution of blocks, driver."""

import threading

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.sim import SimProvider
from unigpu.backends.sim.barrier import BarrierAbortedError, BlockBarrier, ConditionBarrier
from unigpu.backends.sim.barrier_requests import BarrierRequest, BarrierVote
from unigpu.backends.sim.cooperative import BarrierRewriter
from unigpu.backends.sim.checked import (BoundsCheckedArray, CheckedArray, MemoryState,
                                         NumberedMemory, checked)
from unigpu.backends.sim.analysis import uses_barrier
from unigpu.backends.sim.provider import grid_executor
from unigpu.backends.sim.runtime import WARP_SIZE, BlockState, SharedBlock, ThreadRuntime
from unigpu.compiler.source import TreeRewriter
from unigpu.core.dims import Extent3
from unigpu.core.launch import LaunchParameters
from unigpu.errors import LaunchError
from unigpu.lang.runtime import Geometry

from unit.mocks import realizes


class TestCheckedArray:
    def test_valid_accesses(self):
        array = checked(np.zeros((2, 3)), NumberedMemory())
        array[1, 2] = 5
        assert isinstance(array, CheckedArray) and array[1, 2] == 5
        assert array[np.int64(1), 2] == 5

    @pytest.mark.parametrize("index, message", [
        ((2, 0), "out of bounds"), ((-1, 0), "out of bounds"), (0, "exactly 2"),
        ((slice(0, 1), 0), "slices"), ((0.5, 0), "integer"), ((True, 0), "integer"),
    ])
    def test_invalid_accesses(self, index, message):
        array = checked(np.zeros((2, 3)), NumberedMemory())
        with pytest.raises(IndexError, match=message):
            array[index]
        with pytest.raises(IndexError, match=message):
            array[index] = 1


class TestBlockBarrier:
    def run(self, parties, body):
        barrier = ConditionBarrier(parties, WARP_SIZE)
        results, threads = [None] * parties, []
        for rank in range(parties):
            def target(rank=rank):
                try:
                    results[rank] = body(barrier, rank)
                finally:
                    barrier.leave(0)
            threads.append(threading.Thread(target=target))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        return results

    def test_counts_contributions_per_generation(self):
        def body(barrier, rank):
            first = barrier.wait(rank % 2)
            second = barrier.wait(1)
            return first, second

        assert self.run(4, body) == [(2, 4)] * 4

    def test_finished_threads_do_not_block_the_others(self):
        def body(barrier, rank):
            if rank == 0:
                return "gone"
            return barrier.wait(1)

        assert self.run(3, body) == ["gone", 2, 2]

    def test_abort_releases_waiting_threads(self):
        barrier = ConditionBarrier(2, WARP_SIZE)
        errors = []

        def waiter():
            try:
                barrier.wait()
            except BarrierAbortedError:
                errors.append("abandon")

        thread = threading.Thread(target=waiter)
        thread.start()
        barrier.abort()
        thread.join(timeout=5)
        assert errors == ["abandon"]
        with pytest.raises(BarrierAbortedError):
            barrier.wait()


def plain(a):
    a[0] = 1


def with_barrier(a):
    gpu.syncthreads()


@gpu.jit(device=True)
def device_with_barrier():
    gpu.syncthreads_or(1)


def calls_device(a):
    device_with_barrier()


def nested(a):
    def inner():
        gpu.syncthreads_count(1)
    inner()


def test_barrier_detection():
    assert not uses_barrier(plain)
    assert uses_barrier(with_barrier) and uses_barrier(calls_device) and uses_barrier(nested)


def test_runtime_primitives():
    block = SharedBlock(ConditionBarrier(1, WARP_SIZE), dynamic_shared_bytes=12,
                        memory=NumberedMemory())
    geometry = {g: Extent3(1, 1, 1) for g in Geometry}
    runtime = ThreadRuntime(geometry, block, threading.Lock())
    assert runtime.geometry(Geometry.BLOCK_DIM) == Extent3(1, 1, 1)
    site = object()
    assert runtime.shared_array((2,), np.dtype(np.int32), site) is \
        runtime.shared_array((2,), np.dtype(np.int32), site)
    assert runtime.dynamic_shared_array(np.dtype(np.float32)).shape == (3,)
    with pytest.raises(LaunchError, match="multiple"):
        runtime.dynamic_shared_array(np.dtype(np.float64))
    assert runtime.local_array((2, 2), np.dtype(np.int8)).shape == (2, 2)
    assert runtime.syncthreads_count(True) == 1
    runtime.syncthreads()
    counter = np.zeros(1, np.int32)
    assert runtime.atomic_update(counter, 0, lambda old: old + 5) == 0 and counter[0] == 5


def failing(a):
    if gpu.threadIdx.x == 3:
        raise ValueError("deliberate failure")
    gpu.syncthreads()


def failing_sequential(a):
    if gpu.blockIdx.x == 1:
        raise ValueError("sequential failure")


@pytest.mark.parametrize("kernel, threads, expected", [
    (failing, 8, "threadIdx=(3, 0, 0)"),
    (failing_sequential, 2, "blockIdx=(1, 0, 0)"),
])
def test_errors_mention_the_thread(kernel, threads, expected):
    with pytest.raises(ValueError) as error:
        grid_executor().run(kernel, LaunchParameters.create((2, threads)), [None])
    assert expected in "".join(error.value.__notes__)


def test_sim_provider_and_driver():
    provider = SimProvider()
    device = provider.get_platforms()[0].get_devices()[0]
    assert device.info.device_type is gpu.DeviceType.SIMULATOR
    assert device.info.max_threads_per_block == 1024
    driver = device.create_driver()
    assert "def plain" in driver.inspect(type("K", (), {"py_func": plain}), [])
    buffer = driver.allocate(8)
    other = driver.allocate(8)
    buffer.write(np.arange(8, dtype=np.uint8), driver.default_stream)
    other.copy_from(buffer, driver.default_stream)
    out = np.zeros(8, np.uint8)
    other.read(out, driver.default_stream)
    np.testing.assert_array_equal(out, np.arange(8))
    driver.create_stream().synchronize()


def test_physical_memory_fallback(monkeypatch):
    from unigpu.backends.sim import provider as sim_provider

    def broken(name):
        raise ValueError(name)

    monkeypatch.setattr(sim_provider.os, "sysconf", broken)
    assert sim_provider._physical_memory() == 0


def test_numpy_keeps_full_access_for_printing_and_comparisons(capsys):
    array = checked(np.arange(6.0).reshape(2, 3), NumberedMemory())
    print(array)
    assert "[[0. 1. 2.]" in capsys.readouterr().out
    np.testing.assert_array_equal(array, np.arange(6.0).reshape(2, 3))
    with pytest.raises(IndexError, match="slices"):
        array[0, 0:2]


def test_print_of_a_shared_array_inside_a_kernel(sim_device, capsys):
    @gpu.jit
    def show(a):
        t = gpu.shared.array(3, gpu.int32)
        t[gpu.threadIdx.x] = gpu.threadIdx.x
        gpu.syncthreads()
        if gpu.threadIdx.x == 0:
            print(t)

    show[1, 3](gpu.device_array(1, np.int32))
    assert "[0 1 2]" in capsys.readouterr().out


def test_each_part_of_the_simulator_realizes_its_interface():
    assert realizes(ConditionBarrier, BlockBarrier) and realizes(SharedBlock, BlockState)
    assert realizes(BoundsCheckedArray, CheckedArray) and realizes(BarrierVote, BarrierRequest)
    assert realizes(BarrierRewriter, TreeRewriter) and realizes(NumberedMemory, MemoryState)
