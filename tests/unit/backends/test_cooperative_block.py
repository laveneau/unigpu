"""Threads of a block advancing together, from barrier to barrier (unit: the block, the
runtimes, the threads, their progress, the watches, the requests of the barriers and the
diagnostics are mocked; the kernels are generators written by hand)."""

import pytest

from unigpu.backends.sim import cooperative_block
from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.barrier_requests import LOOP, BarrierRequest, BarrierVote
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.cooperative_thread import ThreadFactory
from unigpu.backends.sim.progress import ProgressWatch, WatchFactory
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.backends.sim.thread_progress import ProgressFactory, ThreadProgress
from unigpu.errors import DeadlockError, DivergentBarrierError

from ..mocks import function_of, mock_of
from .sim_doubles import (Activation, block_state, cooperative_thread, patched_diagnostics,
                          thread_runtimes)


@pytest.fixture
def runtimes():
    return thread_runtimes(block_state(mock_of(BlockBarrier)))


@pytest.fixture
def activation():
    return Activation()


@pytest.fixture
def threads(activation):
    factory = function_of(ThreadFactory)
    factory.made = []

    def make(runtime, generator, progress):
        factory.made.append(cooperative_thread(activation, runtime, generator))
        return factory.made[-1]
    factory.side_effect = make
    return factory


@pytest.fixture
def progresses():
    factory = function_of(ProgressFactory)
    factory.side_effect = lambda memory: mock_of(ThreadProgress)
    return factory


@pytest.fixture
def watches():
    """Each watch is a new mock, which never tells that its threads have stalled."""
    made = []

    def make(memory):
        made.append(mock_of(ProgressWatch))
        made[-1].stalled.return_value = False
        return made[-1]
    factory = function_of(WatchFactory)
    factory.side_effect = make
    factory.made = made
    return factory


@pytest.fixture
def block(threads, progresses, watches):
    return CooperativeBlock(threads, progresses, watches)


def request(kind="syncthreads", contribution=0, line=1, reply=None):
    """Mock of the request of a thread at a barrier, replying ``reply`` (a function of the
    count of the block)."""
    barrier = mock_of(BarrierRequest, kind=kind, contribution=contribution, line=line)
    barrier.reply.side_effect = lambda count, threads: reply and reply(count, threads)
    return barrier


def test_the_cooperative_block_is_a_block_strategy():
    assert issubclass(CooperativeBlock, BlockStrategy)
    assert issubclass(BarrierVote, BarrierRequest)


def test_an_empty_block_has_no_thread(block, threads, watches):
    def kernel():
        yield request()

    block.run(kernel, (), [])
    threads.assert_not_called()
    watches.assert_not_called()


def test_the_threads_wait_for_each_other_at_a_barrier(block, runtimes, activation):
    log = []

    def kernel(prefix):
        log.append(f"{prefix}{activation.rank()}")
        yield request()
        log.append(f"after{activation.rank()}")

    block.run(kernel, ("before",), runtimes)
    assert log == ["before0", "before1", "before2", "after0", "after1", "after2"]


def test_a_request_is_replied_with_the_count_of_the_block(block, runtimes, activation):
    counts = []

    def kernel():
        counts.append((yield request("syncthreads_count", int(activation.rank() > 0),
                                     reply=lambda count, threads: (count, threads))))

    block.run(kernel, (), runtimes)
    assert counts == [(2, 3)] * 3


def test_a_thread_that_ends_is_no_longer_waited_for(block, runtimes, activation):
    log = []

    def kernel():
        if activation.rank() == 0:
            return
        yield request()
        log.append(activation.rank())

    block.run(kernel, (), runtimes)
    assert log == [1, 2]


def test_threads_waiting_at_different_barriers_diverge(block, runtimes, activation):
    def kernel():
        yield request(line=3 if activation.rank() else 5)

    with pytest.raises(DivergentBarrierError, match=r"\(line 3 \(syncthreads\), line 5"):
        block.run(kernel, (), runtimes)


@pytest.fixture
def warps():
    """Two warps of two threads."""
    return thread_runtimes(block_state(mock_of(BlockBarrier)), count=4, warpsize=2)


def test_the_threads_of_a_warp_wait_for_each_other(block, warps, activation):
    log = []

    def kernel():
        log.append(f"before{activation.rank()}")
        yield request("syncwarp")
        log.append(f"after{activation.rank()}")

    block.run(kernel, (), warps)
    assert log.index("before1") < log.index("after0") and log.index("before0") < \
        log.index("after1")
    assert sorted(log) == [f"{when}{rank}" for when in ("after", "before") for rank in range(4)]


def test_a_warp_synchronizes_without_the_others(block, warps, activation):
    log = []

    def kernel():
        for step in range(2 if activation.rank() < 2 else 0):
            yield request("syncwarp")
            log.append((step, activation.rank()))
        yield request("syncthreads", line=9)
        log.append(("end", activation.rank()))

    block.run(kernel, (), warps)
    assert log[:4] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert sorted(log[4:]) == [("end", rank) for rank in range(4)]


def test_each_warp_goes_up_to_the_barrier_of_the_block_before_the_next_one(
        block, warps, activation):
    log = []

    def kernel():
        for step in range(3):
            log.append((step, activation.rank()))
            yield request("syncwarp")
        yield request("syncthreads", line=9)
        log.append(("end", activation.rank()))

    block.run(kernel, (), warps)
    assert log == [(step, rank) for warp in ((0, 1), (2, 3)) for step in range(3)
                   for rank in warp] + [("end", rank) for rank in range(4)]


def test_the_warps_go_one_after_the_other_after_a_barrier_of_the_block_too(
        block, warps, activation):
    log = []

    def kernel():
        yield request("syncthreads")
        log.append(activation.rank())
        yield request("syncwarp")
        log.append(activation.rank())

    block.run(kernel, (), warps)
    assert log == [0, 1, 0, 1, 2, 3, 2, 3]


def test_a_warp_no_longer_waits_for_a_thread_that_ends(block, warps, activation):
    log = []

    def kernel():
        if activation.rank() == 1:
            return
        yield request("syncwarp")
        log.append(activation.rank())

    block.run(kernel, (), warps)
    assert sorted(log) == [0, 2, 3]


def test_threads_of_a_warp_at_different_barriers_diverge(block, warps, activation):
    def kernel():
        yield request("syncwarp", line=3 if activation.rank() else 5)

    with pytest.raises(DivergentBarrierError, match=r"same warp.*line 3 \(syncwarp\), line 5"):
        block.run(kernel, (), warps)


def test_a_warp_barrier_does_not_meet_a_block_barrier(block, warps, activation):
    def kernel():
        yield request("syncwarp" if activation.rank() == 0 else "syncthreads")

    with pytest.raises(DivergentBarrierError, match=r"same block.*syncthreads\), line 1 \(syncw"):
        block.run(kernel, (), warps)


def test_each_thread_has_its_own_progress(block, runtimes, threads, progresses, watches):
    def kernel():
        yield request()

    block.run(kernel, (), runtimes)
    given = [call.args[2] for call in threads.call_args_list]
    assert [call.args[0] for call in threads.call_args_list] == runtimes
    assert len({id(progress) for progress in given}) == 3
    memory = runtimes[0].block.memory
    assert [call.args for call in progresses.call_args_list] == [(memory,)] * 3
    watches.assert_called_once_with(memory)


def waiting_for(flag, log, activation):
    """Kernel whose first thread waits, in a loop, for another one to raise ``flag``."""
    def kernel():
        while activation.rank() == 0 and not flag:
            yield request(LOOP)
        flag.append(activation.rank())
        log.append(activation.rank())
        yield request()
    return kernel


def test_a_thread_that_waits_in_a_loop_lets_the_others_run(block, runtimes, activation):
    log = []
    block.run(waiting_for([], log, activation), (), runtimes)
    assert log == [1, 2, 0]


def test_a_warp_that_waits_in_a_loop_lets_the_next_ones_run(block, warps, activation):
    flag, log = [], []

    def kernel():
        if activation.rank() < 2:
            while not flag:
                yield request(LOOP)
                yield request("syncwarp")
        yield request("syncwarp")
        flag.append(activation.rank())
        log.append(activation.rank())

    block.run(kernel, (), warps)
    assert sorted(log[:2]) == [2, 3] and sorted(log[2:]) == [0, 1]


def test_a_barrier_waits_for_the_threads_that_are_in_a_loop(block, runtimes, activation):
    log = []

    def kernel():
        for _ in range(3 if activation.rank() == 1 else 0):
            yield request(LOOP)
        log.append(activation.rank())
        yield request()
        log.append("after")

    block.run(kernel, (), runtimes)
    assert log == [0, 2, 1, "after", "after", "after"]


def test_the_progress_is_watched_only_when_threads_wait_in_a_loop(block, runtimes, watches):
    def kernel():
        yield request()

    block.run(kernel, (), runtimes)
    assert not any(watch.stalled.called for watch in watches.made)


def stalling_block(block, watches, after):
    """``block``, whose watch tells that the threads have stalled, after ``after`` turns."""
    def make(memory, original=watches.side_effect):
        watch = original(memory)
        watch.stalled.side_effect = [False] * after + [True]
        return watch
    watches.side_effect = make
    return block


def test_threads_that_can_no_longer_progress_are_in_a_deadlock(block, runtimes, activation,
                                                               watches, monkeypatch):
    annotate, turns = patched_diagnostics(monkeypatch, cooperative_block), []

    def kernel():
        while activation.rank() == 1:
            turns.append(activation.rank())
            yield request(LOOP, line=5)
        yield request(line=9)

    with pytest.raises(DeadlockError, match=r"1 thread at line 5 \(while\), "
                                            r"2 threads at line 9 \(syncthreads\)") as raised:
        stalling_block(block, watches, after=2).run(kernel, (), runtimes)
    assert turns == [1, 1, 1]
    annotate.assert_called_once_with(raised.value, "thread 1")


def test_threads_that_are_all_stuck_are_in_a_deadlock_at_once(
        block, runtimes, activation, threads, watches, monkeypatch):
    annotate, turns = patched_diagnostics(monkeypatch, cooperative_block), []

    def kernel():
        while activation.rank() > 0:
            turns.append(activation.rank())
            threads.made[activation.rank()].stuck = True
            yield request(LOOP, line=5)
        yield request(line=9)

    with pytest.raises(DeadlockError, match=r"2 threads at line 5 \(while\), "
                                            r"1 thread at line 9 \(syncthreads\)") as raised:
        block.run(kernel, (), runtimes)
    assert turns == [1, 2] and not any(watch.stalled.called for watch in watches.made)
    annotate.assert_called_once_with(raised.value, "thread 1")


def test_a_stuck_thread_does_not_run_while_another_one_may_progress(
        block, runtimes, activation, threads):
    turns = []

    def kernel():
        rank = activation.rank()
        for turn in range(3 if rank == 1 else 1):
            turns.append((rank, turn))
            threads.made[rank].stuck = rank == 0
            yield request(LOOP)
        threads.made[0].stuck = False  # the memory changes
        turns.append((rank, "end"))

    block.run(kernel, (), runtimes)
    assert turns == [(0, 0), (1, 0), (2, 0), (1, 1), (2, "end"), (0, "end"), (1, 2), (1, "end")]


def test_the_state_of_the_block_is_that_of_its_threads(block, runtimes, activation, watches,
                                                       monkeypatch):
    patched_diagnostics(monkeypatch, cooperative_block)
    stops = {0: request(LOOP), 2: request()}

    def kernel():
        while activation.rank() != 1:
            yield stops[activation.rank()]

    with pytest.raises(DeadlockError):
        stalling_block(block, watches, after=0).run(kernel, (), runtimes)
    ((capture,),) = [call.args for watch in watches.made for call in watch.stalled.call_args_list]
    assert capture() == (stops[0], stops[2])
