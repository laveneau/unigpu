"""Cooperative execution of the threads of a block, one warp after the other.

The warps go one after the other: each one crosses all its own barriers
(``syncwarp()``) and reaches the barrier of the block, or the end of the kernel,
before the next one moves. If they advanced together, a ``syncwarp()`` would also
synchronize the warps with each other, and hide a missing ``syncthreads()``.

A thread that turns in a loop without any progress lets the others run: they may
change what it waits for. When only such threads can run, nothing will ever change
if each one is stuck until the memory changes, or if the state of the whole block
comes back while the memory has not changed: this is a **deadlock**.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any, Callable, List, Sequence, Set

from ...errors import DeadlockError, DivergentBarrierError
from .barrier_requests import LOOP, WARP_BARRIER, BarrierRequest
from .cooperative_thread import CooperativeThread, ThreadFactory
from .diagnostics import annotate, describe_thread
from .progress import ProgressWatch, WatchFactory
from .runtime import ThreadRuntime
from .strategy import BlockStrategy
from .thread_progress import ProgressFactory


class CooperativeBlock(BlockStrategy):
    """Run the threads of a block in steps, from one barrier of the block to the next,
    one warp after the other.

    :param threads: makes each thread of a block.
    :param progresses: makes the progress of each thread.
    :param watches: makes the watch of the block.
    """

    def __init__(self, threads: ThreadFactory, progresses: ProgressFactory,
                 watches: WatchFactory):
        """Keep what makes the threads, their progress and the watches of each block."""
        self._threads = threads
        self._progresses = progresses
        self._watches = watches

    def run(self, kernel: Callable[..., Any], args: Sequence[Any],
            runtimes: Sequence[ThreadRuntime]) -> None:
        """Run the generator version ``kernel`` for each thread of the block.

        :param kernel: generator version of the kernel.
        :param args: arguments of the kernel.
        :param runtimes: primitives of each thread, in the order of the block.
        """
        threads = [self._threads(runtime, kernel(*args), self._progresses(runtime.block.memory))
                   for runtime in runtimes]
        if threads:
            _run_to_the_end(threads, self._watches(threads[0].runtime.block.memory))


def _run_to_the_end(threads: Sequence[CooperativeThread], watch: ProgressWatch) -> None:
    """Run the threads of a block up to the end of the kernel.

    :param threads: threads of the block, in order.
    :param watch: watch of the whole block.
    :raises DivergentBarrierError: if they wait at different barriers.
    :raises DeadlockError: if they can no longer progress.
    """
    warps = [list(warp) for _, warp in itertools.groupby(threads, _warp_of)]
    waiting = _run_warps(warps)
    while waiting:
        looping = [thread for thread in waiting if _kinds([thread]) == {LOOP}]
        if looping:
            _check_progress(waiting, looping, watch)
            _resume([thread for thread in looping if not thread.stuck])
        else:
            _release_block(waiting, len(threads))
        waiting = _run_warps(warps)


def _warp_of(thread: CooperativeThread) -> int:
    """Give the warp of a thread, to group the threads.

    :param thread: thread of the block.
    :return: index of its warp.
    """
    return thread.runtime.warp


def _run_warps(warps: Sequence[Sequence[CooperativeThread]]) -> List[CooperativeThread]:
    """Run each warp in turn, as far as it can go alone.

    :param warps: threads of each warp of the block.
    :return: the threads that then wait, at a barrier of the block or in a loop.
    """
    return [thread for warp in warps for thread in _run_warp(warp)]


def _run_warp(warp: Sequence[CooperativeThread]) -> List[CooperativeThread]:
    """Run the threads of a warp past its own barriers.

    :param warp: threads of the warp.
    :return: those that then wait.
    """
    waiting = _run_ready(warp)
    while _at_warp_barrier(waiting):
        _resume(waiting)
        waiting = _run_ready(warp)
    return waiting


def _run_ready(warp: Sequence[CooperativeThread]) -> List[CooperativeThread]:
    """Run the threads of a warp that can, up to their next stop.

    :param warp: threads of the warp.
    :return: all those that then wait, those that could not run included.
    """
    for thread in warp:
        if thread.ready:
            thread.run()
    return [thread for thread in warp if thread.request is not None]


def _resume(waiting: Sequence[CooperativeThread]) -> None:
    """Let threads leave their stop, without any reply.

    :param waiting: threads that wait.
    """
    for thread in waiting:
        thread.resume()


def _requests(waiting: Sequence[CooperativeThread]) -> List[BarrierRequest]:
    """Collect what threads wait for.

    :param waiting: threads that wait.
    :return: their requests, in the same order.
    """
    return [thread.request for thread in waiting if thread.request is not None]


def _kinds(waiting: Sequence[CooperativeThread]) -> Set[str]:
    """Find the kinds of stops where threads wait.

    :param waiting: threads that wait.
    :return: the different kinds.
    """
    return {request.kind for request in _requests(waiting)}


def _at_warp_barrier(waiting: Sequence[CooperativeThread]) -> bool:
    """Tell whether the threads of a warp, if any is left, all wait at the barrier of the warp.

    :param waiting: threads of the warp that wait.
    :return: false if one of them waits elsewhere, or if none is left.
    :raises DivergentBarrierError: if they do, but not all at the same one.
    """
    if _kinds(waiting) != {WARP_BARRIER}:
        return False
    _check_convergence(_requests(waiting), "warp")
    return True


def _release_block(waiting: Sequence[CooperativeThread], size: int) -> None:
    """Give the reply of their barrier to the threads of a block.

    :param waiting: threads that wait at a barrier; the others have ended.
    :param size: number of threads of the block, the ended ones included.
    :raises DivergentBarrierError: if they wait at different barriers.
    """
    requests = _requests(waiting)
    _check_convergence(requests, "block")
    count = sum(request.contribution for request in requests)
    for thread, request in zip(waiting, requests):
        thread.resume(request.reply(count, size))


def _check_convergence(requests: Sequence[BarrierRequest], group: str) -> None:
    """Check that threads wait at the same barrier.

    :param requests: request of each thread.
    :param group: ``"warp"`` or ``"block"``, for the error message.
    :raises DivergentBarrierError: if their kinds or their lines differ.
    """
    sites = sorted({(request.line, request.kind) for request in requests})
    if len(sites) > 1:
        lines = ", ".join(f"line {line} ({kind})" for line, kind in sites)
        raise DivergentBarrierError(
            f"divergent barrier: threads of the same {group} wait at different "
            f"barriers ({lines}). On a real GPU, the kernel hangs or gives an undefined "
            f"result: each barrier must be reached by every thread of the {group}.")


def _check_progress(waiting: Sequence[CooperativeThread],
                    looping: Sequence[CooperativeThread], watch: ProgressWatch) -> None:
    """Check that the threads of a block can still progress. The note of the error designates the
    first thread that turns in a loop.

    :param waiting: all the threads of the block that wait.
    :param looping: those that turn in a loop.
    :param watch: watch of the whole block.
    :raises DeadlockError: if they can no longer progress.
    """
    if (all(thread.stuck for thread in looping)
            or watch.stalled(lambda: tuple(thread.state() for thread in waiting))):
        error = DeadlockError(_deadlock_message(_requests(waiting)))
        annotate(error, describe_thread(looping[0].runtime))
        raise error


def _deadlock_message(requests: Sequence[BarrierRequest]) -> str:
    """Describe a deadlock.

    :param requests: request of each thread that waits.
    :return: number of threads at each line, and what a real GPU would do.
    """
    sites = Counter((request.line, request.kind) for request in requests)
    places = ", ".join(f"{count} thread{'s' if count > 1 else ''} at line {line} ({kind})"
                       for (line, kind), count in sorted(sites.items()))
    return (f"deadlock: no thread of the block can progress any more, and the memory no "
            f"longer changes ({places}). On a real GPU, the kernel hangs, unless another "
            f"block changes what a loop waits for: never rely on it, the blocks may run one "
            f"after the other.")
