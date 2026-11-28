"""Strategies that run the threads of a simulated block (unit: the block and its
barrier are mocked; the threads are those of the system)."""

import threading

import pytest

from unigpu.backends.sim import executor
from unigpu.backends.sim.barrier import BarrierAbortedError, BlockBarrier
from unigpu.backends.sim.executor import SequentialBlock, ThreadedBlock
from unigpu.backends.sim.runtime import BlockState, ThreadRuntime
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.core.dims import Extent3
from unigpu.lang.runtime import Geometry, current_runtime

from ..mocks import mock_of


@pytest.fixture
def block():
    return mock_of(BlockState, barrier=mock_of(BlockBarrier))


@pytest.fixture
def runtimes(block):
    lock = threading.Lock()
    return [ThreadRuntime({Geometry.THREAD_IDX: Extent3(x, 0, 0),
                           Geometry.BLOCK_IDX: Extent3(0, 0, 0)}, block, lock) for x in range(3)]


def positions(log):
    def kernel(scale):
        log.append(current_runtime().geometry(Geometry.THREAD_IDX).x * scale)
    return kernel


@pytest.mark.parametrize("strategy", [SequentialBlock, ThreadedBlock])
def test_each_thread_runs_the_kernel_in_its_runtime(strategy, runtimes):
    log = []
    strategy().run(positions(log), (10,), runtimes)
    assert sorted(log) == [0, 10, 20] and issubclass(strategy, BlockStrategy)


def failing(rank):
    def kernel():
        if current_runtime().geometry(Geometry.THREAD_IDX).x == rank:
            raise ValueError("failed")
    return kernel


@pytest.mark.parametrize("strategy", [SequentialBlock, ThreadedBlock])
def test_an_error_tells_the_thread_that_raised_it(strategy, runtimes):
    with pytest.raises(ValueError, match="failed") as raised:
        strategy().run(failing(1), (), runtimes)
    assert raised.value.__notes__ == ["(in thread threadIdx=(1, 0, 0), blockIdx=(0, 0, 0))"]


def test_a_failed_thread_releases_the_others(runtimes, block):
    with pytest.raises(ValueError):
        ThreadedBlock().run(failing(0), (), runtimes)
    block.barrier.abort.assert_called_once_with()
    assert block.barrier.leave.call_count == 3


def test_the_threads_released_by_an_aborted_barrier_end_quietly(runtimes):
    def kernel():
        raise BarrierAbortedError
    ThreadedBlock().run(kernel, (), runtimes)


def test_the_threads_are_started_with_a_small_stack(runtimes, monkeypatch):
    sizes = []

    def stack_size(size=None):
        sizes.append(size)
        return 4096
    monkeypatch.setattr(executor.threading, "stack_size", stack_size)
    ThreadedBlock().run(lambda: None, (), runtimes)
    assert sizes == [None, executor.THREAD_STACK_SIZE, 4096]


def test_a_stack_size_imposed_by_the_platform_is_kept(runtimes, monkeypatch):
    def imposed(size=None):
        if size is not None:
            raise RuntimeError("imposed")
        return 0
    monkeypatch.setattr(executor.threading, "stack_size", imposed)
    log = []
    ThreadedBlock().run(positions(log), (1,), runtimes)
    assert sorted(log) == [0, 1, 2]
