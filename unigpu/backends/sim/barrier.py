"""Block barrier for the simulator."""

from __future__ import annotations

import threading
from typing import Dict


class BarrierAbortedError(Exception):
    """Raised in the waiting threads when another thread of the block has failed."""


class BlockBarrier:
    """Reusable barrier between the threads of a block.

    * A thread that finishes the kernel leaves the barrier (:meth:`leave`):
      the others no longer wait for it, as on recent GPUs.
    * :meth:`wait` can accumulate a contribution (``syncthreads_count``):
      each thread receives the sum of the contributions of its generation.

    :param parties: number of threads of the block.
    """

    def __init__(self, parties: int):
        self._parties = parties
        self._arrived = 0
        self._generation = 0
        self._sums: Dict[int, int] = {}
        self._broken = False
        self._condition = threading.Condition()

    def wait(self, contribution: int = 0) -> int:
        """Wait for every thread still active; return the sum of the contributions.

        :raises BarrierAbortedError: if the barrier was broken by :meth:`abort`.
        """
        with self._condition:
            self._raise_if_broken()
            generation = self._generation
            self._sums[generation] = self._sums.get(generation, 0) + contribution
            self._arrived += 1
            self._release_if_complete()
            while generation == self._generation and not self._broken:
                self._condition.wait()
            self._raise_if_broken()
            self._sums.pop(generation - 2, None)
            return self._sums[generation]

    def leave(self) -> None:
        """Remove a thread for good (end of the kernel)."""
        with self._condition:
            self._parties -= 1
            self._release_if_complete()

    def abort(self) -> None:
        """Break the barrier: every waiting thread raises :class:`BarrierAbortedError`."""
        with self._condition:
            self._broken = True
            self._condition.notify_all()

    def _release_if_complete(self) -> None:
        if self._arrived and self._arrived >= self._parties:
            self._arrived = 0
            self._generation += 1
            self._condition.notify_all()

    def _raise_if_broken(self) -> None:
        if self._broken:
            raise BarrierAbortedError
