"""Cooperative execution of the threads of a block, one warp after the other.

The warps go one after the other: each one crosses all its own barriers
(``syncwarp()``) and reaches the barrier of the block, or the end of the kernel,
before the next one moves. If they advanced together, a ``syncwarp()`` would also
synchronize the warps with each other, and hide a missing ``syncthreads()``.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, List, Optional, Sequence, Tuple

from ...errors import DivergentBarrierError
from ...lang.runtime import activated
from .barrier_requests import WARP_BARRIER, BarrierRequest
from .diagnostics import annotate, describe_thread
from .runtime import ThreadRuntime
from .strategy import BlockStrategy

#: A thread of a block: its runtime, its generator and what it sends or receives.
_Thread = Tuple[ThreadRuntime, Any, Any]


def _at_warp_barrier(waiting: Sequence[_Thread]) -> bool:
    """Do the threads of a warp, if any is left, all wait at the barrier of the warp?

    :raises DivergentBarrierError: if they do, but not all at the same one.
    """
    requests = [request for _, _, request in waiting]
    if not requests or any(request.kind != WARP_BARRIER for request in requests):
        return False
    _check_convergence(requests, "warp")
    return True


def _released_block(waiting: Sequence[_Thread], threads: int) -> List[_Thread]:
    """The threads of the block, with the reply of the barrier where they all wait."""
    _check_convergence([request for _, _, request in waiting], "block")
    count = sum(request.contribution for _, _, request in waiting)
    return [(runtime, generator, request.reply(count, threads))
            for runtime, generator, request in waiting]


def _check_convergence(requests: Sequence[BarrierRequest], group: str) -> None:
    """:raises DivergentBarrierError: if the threads of ``group`` wait at different barriers."""
    sites = sorted({(request.line, request.kind) for request in requests})
    if len(sites) > 1:
        lines = ", ".join(f"line {line} ({kind})" for line, kind in sites)
        raise DivergentBarrierError(
            f"divergent barrier: threads of the same {group} wait at different "
            f"barriers ({lines}). On a real GPU, the kernel hangs or gives an undefined "
            f"result: each barrier must be reached by every thread of the {group}.")


class CooperativeBlock(BlockStrategy):
    """Run the threads of a block in steps, from one barrier of the block to the next,
    one warp after the other."""

    def run(self, kernel: Callable[..., Any], args: Sequence[Any],
            runtimes: Sequence[ThreadRuntime]) -> None:
        """Run the generator version ``kernel`` for each thread of the block."""
        pending: List[_Thread] = [(runtime, kernel(*args), None) for runtime in runtimes]
        while pending:
            waiting: List[_Thread] = []
            for _, warp in itertools.groupby(pending, lambda thread: thread[0].warp):
                waiting += self._advanced_warp(list(warp))
            pending = _released_block(waiting, len(runtimes))

    def _advanced_warp(self, pending: Sequence[_Thread]) -> List[_Thread]:
        """The threads of a warp that wait for the block, once past the barriers of the warp."""
        waiting = self._advanced(pending)
        while _at_warp_barrier(waiting):
            waiting = self._advanced([(runtime, generator, None)
                                      for runtime, generator, _ in waiting])
        return waiting

    def _advanced(self, pending: Sequence[_Thread]) -> List[_Thread]:
        """The threads stopped at a barrier, with their request, after their next step."""
        waiting = []
        for runtime, generator, reply in pending:
            request = self._advance(runtime, generator, reply)
            if request is not None:
                waiting.append((runtime, generator, request))
        return waiting

    @staticmethod
    def _advance(runtime: ThreadRuntime, generator: Any,
                 reply: Optional[int]) -> Optional[BarrierRequest]:
        with activated(runtime):
            try:
                return generator.send(reply)
            except StopIteration:
                return None
            except Exception as error:
                annotate(error, describe_thread(runtime))
                raise
