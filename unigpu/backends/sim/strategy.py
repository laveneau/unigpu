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
        """Run ``kernel(*args)`` once per thread runtime."""
