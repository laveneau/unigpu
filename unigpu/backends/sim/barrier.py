"""Barriers of a block and of its warps for the simulator."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, Tuple

from ...errors import DivergentBarrierError

#: Group of all the threads of the block (the other groups are the warps: 0, 1...).
_BLOCK = -1


class BarrierAbortedError(Exception):
    """Raised in the waiting threads when another thread of the block has failed."""


class BlockBarrier(ABC):
    """Reusable barriers between the threads of a block, and between those of each warp.

    * A thread that finishes the kernel leaves the barriers (:meth:`leave`):
      the others no longer wait for it, as on recent GPUs.
    * :meth:`wait` can accumulate a contribution (``syncthreads_count``):
      each thread receives the sum of the contributions of its generation.
    * When every thread waits and none can be released, all of them raise
      :class:`~unigpu.errors.DivergentBarrierError` instead of waiting forever.
    """

    @abstractmethod
    def wait(self, contribution: int = 0) -> int:
        """Wait for every thread of the block that is still active.

        :param contribution: value that the thread adds to the sum.
        :return: the sum of the contributions.
        :raises BarrierAbortedError: if the barrier was broken by :meth:`abort`.
        :raises DivergentBarrierError: if no thread can advance any more.
        """

    @abstractmethod
    def wait_warp(self, warp: int) -> None:
        """Wait for the threads of a warp that are still active (same errors as :meth:`wait`).

        :param warp: index of the warp of the thread.
        """

    @abstractmethod
    def leave(self, warp: int) -> None:
        """Remove a thread for good (end of the kernel).

        :param warp: index of the warp of the thread.
        """

    @abstractmethod
    def abort(self) -> None:
        """Break the barriers: every waiting thread raises :class:`BarrierAbortedError`."""


class ConditionBarrier(BlockBarrier):
    """Barriers of system threads, which wait on one condition variable.

    :param parties: number of threads of the block.
    :param warpsize: number of consecutive threads of a warp.
    """

    def __init__(self, parties: int, warpsize: int):
        """Count the active threads of each group: the block and its warps."""
        self._active = Counter(rank // warpsize for rank in range(parties))
        self._active[_BLOCK] = parties
        self._arrived: Counter[int] = Counter()
        self._generation: Counter[int] = Counter()
        self._sums: Dict[Tuple[int, int], int] = {}
        self._broken = False
        self._diverged = False
        self._condition = threading.Condition()

    def wait(self, contribution: int = 0) -> int:
        """Meet the threads of the whole block."""
        return self._meet(_BLOCK, contribution)

    def wait_warp(self, warp: int) -> None:
        """Meet the threads of the warp, whose contributions are useless."""
        self._meet(warp, 0)

    def _meet(self, group: int, contribution: int) -> int:
        """Wait for the active threads of a group.

        :param group: index of the warp, or ``_BLOCK``.
        :param contribution: value that the thread adds to the sum.
        :return: the sum of the contributions of the generation of the thread.
        """
        with self._condition:
            generation = self._arrive(group, contribution)
            while generation == self._generation[group] and not self._stopped():
                self._condition.wait()
            self._raise_if_stopped()
            self._sums.pop((group, generation - 2), None)
            return self._sums[group, generation]

    def _arrive(self, group: int, contribution: int) -> int:
        """Count the thread and its contribution in the current generation, which it may complete.

        :param group: index of the warp, or ``_BLOCK``.
        :param contribution: value that the thread adds to the sum.
        :return: number of this generation.
        """
        self._raise_if_stopped()
        generation = self._generation[group]
        self._sums[group, generation] = self._sums.get((group, generation), 0) + contribution
        self._arrived[group] += 1
        self._release_or_diverge()
        return generation

    def leave(self, warp: int) -> None:
        """Release the threads that only waited for this one, or make them diverge."""
        with self._condition:
            self._active[warp] -= 1
            self._active[_BLOCK] -= 1
            self._release_or_diverge()

    def abort(self) -> None:
        """Wake up every waiting thread, and refuse those that would arrive later."""
        with self._condition:
            self._broken = True
            self._condition.notify_all()

    def _release_or_diverge(self) -> None:
        """Release the complete groups; the threads diverge if they all still wait."""
        for group in [g for g, arrived in self._arrived.items() if arrived >= self._active[g]]:
            del self._arrived[group]
            self._generation[group] += 1
            self._condition.notify_all()
        if self._arrived and sum(self._arrived.values()) >= self._active[_BLOCK]:
            self._diverged = True
            self._condition.notify_all()

    def _stopped(self) -> bool:
        """Tell whether the barriers can no longer be used.

        :return: true after :meth:`abort` or a divergence.
        """
        return self._broken or self._diverged

    def _raise_if_stopped(self) -> None:
        """Give its error to a thread of barriers that can no longer be used.

        :raises DivergentBarrierError: if the threads have diverged.
        :raises BarrierAbortedError: if another thread has failed.
        """
        if self._diverged:
            raise DivergentBarrierError(
                "divergent barrier: some threads wait at syncwarp(), others at a barrier of "
                "the block (syncthreads()...), and none can advance. On a real GPU, the kernel "
                "hangs: syncwarp() must be reached by every thread of the warp.")
        if self._broken:
            raise BarrierAbortedError
