"""Barrier between the threads of a simulated block (real system threads: the
barrier is a concurrency primitive)."""

import threading

import pytest

from unigpu.backends.sim.barrier import BarrierAbortedError, BlockBarrier, ConditionBarrier


def run(parties, body):
    """Run ``body(barrier, rank)`` in ``parties`` threads; their results, by rank."""
    barrier, results = ConditionBarrier(parties), [None] * parties

    def thread(rank):
        results[rank] = body(barrier, rank)

    threads = [threading.Thread(target=thread, args=(r,)) for r in range(parties)]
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
            barrier.leave()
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
    barrier = ConditionBarrier(2)
    barrier.abort()
    with pytest.raises(BarrierAbortedError):
        barrier.wait()
