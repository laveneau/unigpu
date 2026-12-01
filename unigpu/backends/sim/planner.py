"""Choice of the way to run a kernel in the simulator."""

from __future__ import annotations

import contextlib
import enum
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, Protocol, Sequence, Tuple

from .cooperative import BarrierCompiler, CooperativeUnavailableError
from .strategy import BlockStrategy


class Execution(enum.Enum):
    """How the threads of a block run."""

    SEQUENTIAL = "one after the other"
    COOPERATIVE = "together, from barrier to barrier"
    THREADED = "one Python thread per GPU thread"


class BarrierDetector(Protocol):
    """Does a kernel (or a device function it calls) use a barrier?"""

    def __call__(self, function: Callable[..., Any]) -> bool:
        """Look for the barriers of a function.

        :param function: Python function.
        :return: true if the function synchronizes its threads.
        """


class KernelPlanner(ABC):
    """Chooses how to run a kernel."""

    @abstractmethod
    def plan(self, kernel: Callable[..., Any]) -> Tuple[Callable[..., Any], BlockStrategy]:
        """Choose how to run a kernel.

        :param kernel: Python function of the kernel.
        :return: function to run (the kernel or its generator version), and block strategy suited
            to it.
        """


class ExecutionPlanner(KernelPlanner):
    """Choose the execution that detects the most errors of a kernel.

    :param compilers: cooperative rewritings of kernels (shared, cached), the one that
        detects the most errors first.
    :param strategies: the way to run a block, for each kind of execution.
    :param uses_barrier: detection of the barriers.
    """

    def __init__(self, compilers: Sequence[BarrierCompiler],
                 strategies: Mapping[Execution, BlockStrategy], uses_barrier: BarrierDetector):
        """Keep the compilers in their order of preference."""
        self._compilers = compilers
        self._strategies = strategies
        self._uses_barrier = uses_barrier

    def plan(self, kernel: Callable[..., Any]) -> Tuple[Callable[..., Any], BlockStrategy]:
        """Try each compiler in turn. If they all refuse the kernel, only its barriers require one
        system thread per GPU thread."""
        for compiler in self._compilers:
            with contextlib.suppress(CooperativeUnavailableError):
                return compiler.compile(kernel), self._strategies[Execution.COOPERATIVE]
        barriers = self._uses_barrier(kernel)
        return kernel, self._strategies[Execution.THREADED if barriers else Execution.SEQUENTIAL]
