"""Contract of the strategies that run a block of threads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

from .runtime import ThreadRuntime


class BlockStrategy(ABC):
    """A way to run the threads of a block."""

    @abstractmethod
    def run(self, kernel: Callable[..., Any], args: Sequence[Any],
            runtimes: Sequence[ThreadRuntime]) -> None:
        """Run a kernel once per thread of a block.

        :param kernel: function chosen by the planner for this strategy.
        :param args: arguments of the kernel.
        :param runtimes: primitives of each thread, in the order of the block.
        """
