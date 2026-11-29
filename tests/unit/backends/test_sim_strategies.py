"""Strategies that run the threads of a simulated block (unit: the block, its barrier, the
runtimes, their activation and the diagnostics are mocked; the threads are those of the
system)."""

import pytest

from unigpu.backends.sim import executor
from unigpu.backends.sim.barrier import BarrierAbortedError, BlockBarrier
from unigpu.backends.sim.executor import SequentialBlock, ThreadedBlock
from unigpu.backends.sim.strategy import BlockStrategy

from ..mocks import mock_of
from .sim_doubles import block_state, patched_activation, patched_diagnostics, thread_runtimes


@pytest.fixture
def block():
    return block_state(mock_of(BlockBarrier))


@pytest.fixture
def runtimes(block):
    return thread_runtimes(block)


@pytest.fixture
def activation(monkeypatch):
    return patched_activation(monkeypatch, executor)


@pytest.fixture
def annotate(monkeypatch):
    return patched_diagnostics(monkeypatch, executor)


def positions(log, activation):
    def kernel(scale):
        log.append(activation.rank() * scale)
    return kernel


@pytest.mark.parametrize("strategy", [SequentialBlock, ThreadedBlock])
def test_each_thread_runs_the_kernel_in_its_runtime(strategy, runtimes, activation):
    log = []
    strategy().run(positions(log, activation), (10,), runtimes)
    assert sorted(log) == [0, 10, 20] and issubclass(strategy, BlockStrategy)


def failing(rank, activation):
    def kernel():
        if activation.rank() == rank:
            raise ValueError("failed")
    return kernel


@pytest.mark.parametrize("strategy", [SequentialBlock, ThreadedBlock])
def test_an_error_tells_the_thread_that_raised_it(strategy, runtimes, activation, annotate):
    with pytest.raises(ValueError, match="failed") as raised:
        strategy().run(failing(1, activation), (), runtimes)
    annotate.assert_called_once_with(raised.value, "thread 1")


def test_a_failed_thread_releases_the_others(runtimes, block, activation, annotate):
    with pytest.raises(ValueError):
        ThreadedBlock().run(failing(0, activation), (), runtimes)
    block.barrier.abort.assert_called_once_with()
    assert [c.args for c in block.barrier.leave.call_args_list] == [(0,)] * 3


def test_the_threads_released_by_an_aborted_barrier_end_quietly(runtimes, activation, annotate):
    def kernel():
        raise BarrierAbortedError
    ThreadedBlock().run(kernel, (), runtimes)
    annotate.assert_not_called()


def test_the_threads_are_started_with_a_small_stack(runtimes, activation, monkeypatch):
    sizes = []

    def stack_size(size=None):
        sizes.append(size)
        return 4096
    monkeypatch.setattr(executor.threading, "stack_size", stack_size)
    ThreadedBlock().run(lambda: None, (), runtimes)
    assert sizes == [None, executor.THREAD_STACK_SIZE, 4096]


def test_a_stack_size_imposed_by_the_platform_is_kept(runtimes, activation, monkeypatch):
    def imposed(size=None):
        if size is not None:
            raise RuntimeError("imposed")
        return 0
    monkeypatch.setattr(executor.threading, "stack_size", imposed)
    log = []
    ThreadedBlock().run(positions(log, activation), (1,), runtimes)
    assert sorted(log) == [0, 1, 2]
