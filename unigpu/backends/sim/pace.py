"""Number of turns of a ``while`` loop between two stops of a thread.

Close stops find a deadlock quickly, but slow down the long loops. They are close
when a thread may start to wait, then further and further apart. This depends on the
turns only, never on the time: the simulator stays deterministic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Tuple

from .checked import MemoryState

#: Turns between two stops, as a tuple: a loop goes through it faster than a ``range``.
Turns = Tuple[int, ...]

#: Start of the names of the variables of a kernel that only decide when its loops stop.
PACE_PREFIX = "_ug_pace_"

#: Numbers of turns of the first groups, the last one being that of all the next groups. Each
#: one is a multiple of the previous ones, and they have many divisors: a cycle whose length
#: divides them comes back at each stop. Larger ones would delay the detection of the other
#: cycles, for a small gain: the stops already cost less than the turns.
_SIZES = (30, 30, 30, 240)

_GROUPS: Tuple[Turns, ...] = tuple(tuple(range(size)) for size in _SIZES)


class TurnPace(ABC):
    """Pace of the stops of a thread in a loop."""

    @abstractmethod
    def next_turns(self) -> Turns:
        """Choose the number of turns up to the next stop.

        :return: what the loop goes through, one item per turn.
        """


class PaceFactory(Protocol):
    """Makes the pace of a loop of a launch that reads and writes a memory."""

    def __call__(self, memory: MemoryState) -> TurnPace:
        """Make the pace of a loop that starts.

        :param memory: what the thread reads and writes.
        :return: the pace, at its first stop.
        """


class GrowingPace(TurnPace):
    """Stops further and further apart, up to a limit, as long as the memory stays the same.

    :param memory: what the thread reads and writes.
    """

    def __init__(self, memory: MemoryState):
        """Start with the closest stops."""
        self._memory = memory
        self._version = memory.version
        self._stops = 0

    def next_turns(self) -> Turns:
        """Go to the next group, or back to the first one if the memory has changed."""
        if self._version != self._memory.version:
            self._version, self._stops = self._memory.version, 0
        turns = _GROUPS[min(self._stops, len(_GROUPS) - 1)]
        self._stops += 1
        return turns
