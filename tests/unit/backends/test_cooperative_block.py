"""Threads of a block advancing together, from barrier to barrier (unit: the block of
the runtimes is mocked; the kernels are generators written by hand)."""

import threading

import pytest

from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.cooperative import BarrierVote, CooperativeBlock
from unigpu.backends.sim.runtime import BlockState, ThreadRuntime
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.core.dims import Extent3
from unigpu.errors import DivergentBarrierError
from unigpu.lang.runtime import Geometry, current_runtime

from ..mocks import mock_of


@pytest.fixture
def runtimes():
    block = mock_of(BlockState, barrier=mock_of(BlockBarrier))
    lock = threading.Lock()
    return [ThreadRuntime({Geometry.THREAD_IDX: Extent3(x, 0, 0),
                           Geometry.BLOCK_IDX: Extent3(0, 0, 0)}, block, lock) for x in range(3)]


def rank():
    return current_runtime().geometry(Geometry.THREAD_IDX).x


def test_the_cooperative_block_is_a_block_strategy():
    assert issubclass(CooperativeBlock, BlockStrategy)


def test_the_threads_wait_for_each_other_at_a_barrier(runtimes):
    log = []

    def kernel(prefix):
        log.append(f"{prefix}{rank()}")
        yield BarrierVote("syncthreads", 0, 1)
        log.append(f"after{rank()}")

    CooperativeBlock().run(kernel, ("before",), runtimes)
    assert log == ["before0", "before1", "before2", "after0", "after1", "after2"]


def test_a_vote_replies_the_count_of_the_block(runtimes):
    counts = []

    def kernel():
        counts.append((yield BarrierVote("syncthreads_count", int(rank() > 0), 1)))

    CooperativeBlock().run(kernel, (), runtimes)
    assert counts == [2, 2, 2]


def test_a_thread_that_ends_is_no_longer_waited_for(runtimes):
    log = []

    def kernel():
        if rank() == 0:
            return
        yield BarrierVote("syncthreads", 0, 1)
        log.append(rank())

    CooperativeBlock().run(kernel, (), runtimes)
    assert log == [1, 2]


def test_threads_waiting_at_different_barriers_diverge(runtimes):
    def kernel():
        yield BarrierVote("syncthreads", 0, 3 if rank() else 5)

    with pytest.raises(DivergentBarrierError, match=r"\(line 3 \(syncthreads\), line 5"):
        CooperativeBlock().run(kernel, (), runtimes)


def test_an_error_tells_the_thread_that_raised_it(runtimes):
    def kernel():
        yield BarrierVote("syncthreads", 0, 1)
        if rank() == 2:
            raise ValueError("failed")

    with pytest.raises(ValueError, match="failed") as raised:
        CooperativeBlock().run(kernel, (), runtimes)
    assert raised.value.__notes__ == ["(in thread threadIdx=(2, 0, 0), blockIdx=(0, 0, 0))"]
