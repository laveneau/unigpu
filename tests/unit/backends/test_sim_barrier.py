"""Barrier between the threads of a simulated block (real system threads: the
barrier is a concurrency primitive)."""

import threading

import pytest

from unigpu.backends.sim.barrier import BarrierAbortedError, BlockBarrier, ConditionBarrier
from unigpu.errors import DivergentBarrierError


def run(parties, body):
    """Run ``body(barrier, rank)`` in ``parties`` threads, in warps of two; their results,
    by rank."""
    barrier, results = ConditionBarrier(parties, warpsize=2), [None] * parties

    def thread(rank):
        results[rank] = body(barrier, rank)

    threads = [threading.Thread(target=thread, args=(r,), daemon=True)
               for r in range(parties)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not any(t.is_alive() for t in threads)
    return results


def test_the_condition_barrier_is_a_block_barrier():
    assert issubclass(ConditionBarrier, BlockBarrier)


def test_each_thread_receives_the_sum_of_its_generation():
    def body(barrier, rank):
        return [barrier.wait(rank), barrier.wait(1), barrier.wait()]

    assert run(4, body) == [[6, 4, 0]] * 4


def test_a_thread_that_leaves_is_no_longer_waited_for():
    def body(barrier, rank):
        if rank == 0:
            barrier.leave(0)
            return None
        return barrier.wait(1)

    assert run(3, body) == [None, 2, 2]


def test_an_aborted_barrier_releases_its_threads_before_and_after():
    def body(barrier, rank):
        if rank == 0:
            barrier.abort()
            return "aborted"
        try:
            return barrier.wait()
        except BarrierAbortedError:
            return "released"

    assert run(3, body) == ["aborted", "released", "released"]


def test_an_aborted_barrier_refuses_new_threads():
    barrier = ConditionBarrier(2, warpsize=2)
    barrier.abort()
    with pytest.raises(BarrierAbortedError):
        barrier.wait()


def test_a_warp_waits_for_its_threads_only():
    def body(barrier, rank):
        if rank < 2:
            barrier.wait_warp(0)
            barrier.wait_warp(0)
        return barrier.wait(1)

    assert run(4, body) == [4] * 4


def test_a_warp_no_longer_waits_for_a_thread_that_leaves():
    def body(barrier, rank):
        if rank == 3:
            return barrier.leave(1)
        barrier.wait_warp(rank // 2)
        return "released"

    assert run(4, body) == ["released"] * 3 + [None]


def outcome(wait, *args):
    """What a thread gets from a barrier where the threads diverge."""
    try:
        return wait(*args)
    except DivergentBarrierError as error:
        return str(error)


def test_threads_that_can_no_longer_advance_diverge():
    def body(barrier, rank):
        return outcome(barrier.wait_warp, 0) if rank == 0 else outcome(barrier.wait)

    messages = run(4, body)
    assert len(set(messages)) == 1 and "syncwarp" in messages[0] and "syncthreads" in messages[0]


def test_the_last_thread_that_leaves_can_make_the_others_diverge():
    left = threading.Event()

    def body(barrier, rank):
        if rank == 3:
            left.wait(timeout=0.05)
            return barrier.leave(1)
        return outcome(barrier.wait_warp, 0) if rank == 0 else outcome(barrier.wait)

    messages = run(4, body)
    assert messages[3] is None and all("syncwarp" in message for message in messages[:3])
