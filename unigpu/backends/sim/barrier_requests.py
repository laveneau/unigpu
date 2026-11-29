"""Requests of the threads that stop at a barrier, or in a loop, in the cooperative execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from ...lang.stubs import check_predicate

#: Kind of the barrier of a warp (the others are those of the block).
WARP_BARRIER = "syncwarp"

#: Kind of a stop in a loop, which waits for nobody: the simulator watches the progress.
LOOP = "while"


class BarrierRequest(ABC):
    """Barrier (or loop) reached by a thread: kind, contribution to the vote, source line."""

    kind: str
    contribution: int
    line: int

    @abstractmethod
    def reply(self, count: int, threads: int) -> Optional[int]:
        """Value returned to the thread when the whole block has reached the barrier.

        :param count: sum of the contributions of the threads of the block.
        """


@dataclass(frozen=True)
class BarrierVote(BarrierRequest):
    """Request of a thread, with its vote for the barriers that count."""

    kind: str
    contribution: int
    line: int

    def reply(self, count: int, threads: int) -> Optional[int]:
        if self.kind == "syncthreads_count":
            return count
        if self.kind == "syncthreads_and":
            return int(count == threads)
        if self.kind == "syncthreads_or":
            return int(count > 0)
        return None


def barrier_request(kind: str, predicate: Any, line: int) -> BarrierRequest:
    """Build the request emitted by ``yield`` in place of a barrier, or in a loop."""
    if kind in ("syncthreads", WARP_BARRIER, LOOP):
        return BarrierVote(kind, 0, line)
    check_predicate(kind, predicate)
    return BarrierVote(kind, int(predicate != 0), line)
