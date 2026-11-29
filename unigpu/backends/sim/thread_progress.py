"""Progress of one thread through its ``while`` loops.

A thread whose state comes back, without any change of the memory, only repeats itself:
it lets the others run. If it has not left any barrier in between, nothing but the
memory can make it progress: it is **stuck** until the memory changes. Otherwise, its
progress also depends on the threads that it meets at the barriers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Protocol

from .checked import MemoryState
from .pace import PaceFactory, TurnPace, Turns
from .progress import ProgressWatch, WatchFactory

class ThreadProgress(ABC):
    """Tells when a thread that stops in its loops no longer progresses."""

    @property
    @abstractmethod
    def stuck(self) -> bool:
        """Is it proved that the thread turns in a loop forever, if the memory no longer
        changes, whatever the other threads do?"""

    @abstractmethod
    def leave_barrier(self) -> None:
        """The thread leaves a barrier."""

    @abstractmethod
    def stalled(self, line: int, capture: Callable[[], Any]) -> bool:
        """Has the thread, stopped in the loop of ``line`` in the state given by
        ``capture()``, already had this state since the last change of the memory?"""


    @abstractmethod
    def next_turns(self, line: int) -> Turns:
        """Turns of the thread in the loop of ``line``, up to its next stop."""


class ProgressFactory(Protocol):
    """Makes the progress of a thread of a launch that reads and writes a memory."""

    def __call__(self, memory: MemoryState) -> ThreadProgress:
        """Progress of a thread that has not started."""


class LoopsProgress(ThreadProgress):
    """Watch each loop apart, at its own pace, from one barrier to the next: the turns of a
    loop do not delay the detection in the next one. Across the barriers, watch the first
    stop that follows each of them.

    :param memory: what the threads read and write.
    :param watches: makes the watches.
    :param paces: makes the pace of each loop.
    """

    def __init__(self, memory: MemoryState, watches: WatchFactory, paces: PaceFactory):
        self._memory = memory
        self._across_barriers = watches(memory)
        self._make_watch = watches
        self._make_pace = paces
        self._watches: Dict[int, ProgressWatch] = {}
        self._paces: Dict[int, TurnPace] = {}
        self._left_barrier = False
        self._stuck_version: Optional[int] = None

    @property
    def stuck(self) -> bool:
        return self._stuck_version == self._memory.version

    def leave_barrier(self) -> None:
        self._watches.clear()
        self._paces.clear()
        self._left_barrier = True

    def stalled(self, line: int, capture: Callable[[], Any]) -> bool:
        if self._left_barrier:
            self._left_barrier = False
            return self._across_barriers.stalled(capture)
        if line not in self._watches:
            self._watches[line] = self._make_watch(self._memory)
        if not self._watches[line].stalled(capture):
            return False
        self._stuck_version = self._memory.version
        return True

    def next_turns(self, line: int) -> Turns:
        if line not in self._paces:
            self._paces[line] = self._make_pace(self._memory)
        return self._paces[line].next_turns()
