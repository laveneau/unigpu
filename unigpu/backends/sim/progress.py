"""Detection of the threads that can no longer progress.

The simulator is deterministic: if a state comes back and the memory has not
changed in between, the same turns repeat forever.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Protocol

from .checked import MemoryState


class ProgressWatch(ABC):
    """Watches the progress of a thread, or of the threads of a block."""

    @abstractmethod
    def stalled(self, capture: Callable[[], Any]) -> bool:
        """Tell whether the current state has already been seen since the last change of the memory.

        A cycle may take a few turns to be found, but every answer ``True`` is a proof.

        :param capture: gives the current state, only when it is needed.
        :return: true if the watched threads can only repeat themselves.
        """


class WatchFactory(Protocol):
    """Makes the watch of a launch that reads and writes a memory (:class:`RepeatedState`)."""

    def __call__(self, memory: MemoryState) -> ProgressWatch:
        """Make a watch, which starts over each time the memory changes.

        :param memory: what the watched threads read and write.
        :return: the watch, without any state.
        """


class RepeatedState(ProgressWatch):
    """Compare each state with a single older one, replaced at turns further and further
    apart: this finds a cycle of any length (Brent's algorithm).

    :param memory: what the watched threads read and write.
    """

    def __init__(self, memory: MemoryState):
        """Start without any state."""
        self._memory = memory
        self._restart()

    def stalled(self, capture: Callable[[], Any]) -> bool:
        """Start over if the memory has changed, otherwise compare the state with the kept one."""
        if self._version != self._memory.version:
            self._restart()
            return False
        state = capture()
        if self._turns and state == self._kept:
            return True
        self._keep_from_time_to_time(state)
        return False

    def _restart(self) -> None:
        """Forget the kept state: the memory has changed."""
        self._version = self._memory.version
        self._kept: Any = None
        self._turns, self._next_kept = 0, 1

    def _keep_from_time_to_time(self, state: Any) -> None:
        """Keep the states of turns 1, 2, 4, 8...

        :param state: state of the current turn.
        """
        self._turns += 1
        if self._turns == self._next_kept:
            self._kept, self._next_kept = state, 2 * self._next_kept
