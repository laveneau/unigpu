"""Threads of a block advancing together, from barrier to barrier (unit: the block, the
runtimes, their activation, the requests of the barriers and the diagnostics are mocked; the
kernels are generators written by hand)."""

import pytest

from unigpu.backends.sim import cooperative_block
from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.barrier_requests import BarrierRequest, BarrierVote
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.errors import DivergentBarrierError

from ..mocks import mock_of
from .sim_doubles import block_state, patched_activation, patched_diagnostics, thread_runtimes


@pytest.fixture
def runtimes():
    return thread_runtimes(block_state(mock_of(BlockBarrier)))


@pytest.fixture
def activation(monkeypatch):
    return patched_activation(monkeypatch, cooperative_block)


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


@pytest.fixture
def warps():
    """Two warps of two threads."""
    return thread_runtimes(block_state(mock_of(BlockBarrier)), count=4, warpsize=2)


def test_the_threads_of_a_warp_wait_for_each_other(warps, activation):
    log = []

    def kernel():
        log.append(f"before{activation.rank()}")
        yield request("syncwarp")
        log.append(f"after{activation.rank()}")

    CooperativeBlock().run(kernel, (), warps)
    assert log.index("before1") < log.index("after0") and log.index("before0") < \
        log.index("after1")
    assert sorted(log) == [f"{when}{rank}" for when in ("after", "before") for rank in range(4)]


def test_a_warp_synchronizes_without_the_others(warps, activation):
    log = []

    def kernel():
        for step in range(2 if activation.rank() < 2 else 0):
            yield request("syncwarp")
            log.append((step, activation.rank()))
        yield request("syncthreads", line=9)
        log.append(("end", activation.rank()))

    CooperativeBlock().run(kernel, (), warps)
    assert log[:4] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert sorted(log[4:]) == [("end", rank) for rank in range(4)]


def test_each_warp_goes_up_to_the_barrier_of_the_block_before_the_next_one(warps, activation):
    log = []

    def kernel():
        for step in range(3):
            log.append((step, activation.rank()))
            yield request("syncwarp")
        yield request("syncthreads", line=9)
        log.append(("end", activation.rank()))

    CooperativeBlock().run(kernel, (), warps)
    assert log == [(step, rank) for warp in ((0, 1), (2, 3)) for step in range(3)
                   for rank in warp] + [("end", rank) for rank in range(4)]


def test_the_warps_go_one_after_the_other_after_a_barrier_of_the_block_too(warps, activation):
    log = []

    def kernel():
        yield request("syncthreads")
        log.append(activation.rank())
        yield request("syncwarp")
        log.append(activation.rank())

    CooperativeBlock().run(kernel, (), warps)
    assert log == [0, 1, 0, 1, 2, 3, 2, 3]


def test_a_warp_no_longer_waits_for_a_thread_that_ends(warps, activation):
    log = []

    def kernel():
        if activation.rank() == 1:
            return
        yield request("syncwarp")
        log.append(activation.rank())

    CooperativeBlock().run(kernel, (), warps)
    assert sorted(log) == [0, 2, 3]


def test_threads_of_a_warp_at_different_barriers_diverge(warps, activation):
    def kernel():
        yield request("syncwarp", line=3 if activation.rank() else 5)

    with pytest.raises(DivergentBarrierError, match=r"same warp.*line 3 \(syncwarp\), line 5"):
        CooperativeBlock().run(kernel, (), warps)


def test_a_warp_barrier_does_not_meet_a_block_barrier(warps, activation):
    def kernel():
        yield request("syncwarp" if activation.rank() == 0 else "syncthreads")

    with pytest.raises(DivergentBarrierError, match=r"same block.*syncthreads\), line 1 \(syncw"):
        CooperativeBlock().run(kernel, (), warps)


def test_an_error_tells_the_thread_that_raised_it(runtimes, activation, monkeypatch):
    annotate = patched_diagnostics(monkeypatch, cooperative_block)

    def kernel():
        yield request()
        if activation.rank() == 2:
            raise ValueError("failed")

    with pytest.raises(ValueError, match="failed") as raised:
        CooperativeBlock().run(kernel, (), runtimes)
    annotate.assert_called_once_with(raised.value, "thread 2")
