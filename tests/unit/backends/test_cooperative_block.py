"""Threads of a block advancing together, from barrier to barrier (unit: the block, the
runtimes, their activation, the requests of the barriers and the diagnostics are mocked; the
kernels are generators written by hand)."""

import pytest

from unigpu.backends.sim import cooperative
from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.cooperative import BarrierRequest, BarrierVote, CooperativeBlock
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.errors import DivergentBarrierError

from ..mocks import mock_of
from .sim_doubles import block_state, patched_activation, patched_diagnostics, thread_runtimes


@pytest.fixture
def runtimes():
    return thread_runtimes(block_state(mock_of(BlockBarrier)))


@pytest.fixture
def activation(monkeypatch):
    return patched_activation(monkeypatch, cooperative)


def request(kind="syncthreads", contribution=0, line=1, reply=None):
    """Mock of the request of a thread at a barrier, replying ``reply`` (a function of the
    count of the block)."""
    barrier = mock_of(BarrierRequest, kind=kind, contribution=contribution, line=line)
    barrier.reply.side_effect = lambda count, threads: reply and reply(count, threads)
    return barrier


def test_the_cooperative_block_is_a_block_strategy():
    assert issubclass(CooperativeBlock, BlockStrategy)
    assert issubclass(BarrierVote, BarrierRequest)


def test_the_threads_wait_for_each_other_at_a_barrier(runtimes, activation):
    log = []

    def kernel(prefix):
        log.append(f"{prefix}{activation.rank()}")
        yield request()
        log.append(f"after{activation.rank()}")

    CooperativeBlock().run(kernel, ("before",), runtimes)
    assert log == ["before0", "before1", "before2", "after0", "after1", "after2"]


def test_a_request_is_replied_with_the_count_of_the_block(runtimes, activation):
    counts = []

    def kernel():
        counts.append((yield request("syncthreads_count", int(activation.rank() > 0),
                                     reply=lambda count, threads: (count, threads))))

    CooperativeBlock().run(kernel, (), runtimes)
    assert counts == [(2, 3)] * 3


def test_a_thread_that_ends_is_no_longer_waited_for(runtimes, activation):
    log = []

    def kernel():
        if activation.rank() == 0:
            return
        yield request()
        log.append(activation.rank())

    CooperativeBlock().run(kernel, (), runtimes)
    assert log == [1, 2]


def test_threads_waiting_at_different_barriers_diverge(runtimes, activation):
    def kernel():
        yield request(line=3 if activation.rank() else 5)

    with pytest.raises(DivergentBarrierError, match=r"\(line 3 \(syncthreads\), line 5"):
        CooperativeBlock().run(kernel, (), runtimes)


def test_an_error_tells_the_thread_that_raised_it(runtimes, activation, monkeypatch):
    annotate = patched_diagnostics(monkeypatch, cooperative)

    def kernel():
        yield request()
        if activation.rank() == 2:
            raise ValueError("failed")

    with pytest.raises(ValueError, match="failed") as raised:
        CooperativeBlock().run(kernel, (), runtimes)
    annotate.assert_called_once_with(raised.value, "thread 2")
