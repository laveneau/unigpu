"""Execution of a grid of blocks in the simulator.

Three strategies to run a block (Strategy pattern):

* :class:`SequentialBlock`: the threads run one after the other. Exact when
  the kernel contains no barrier, and the fastest;
* :class:`~unigpu.backends.sim.cooperative.CooperativeBlock`: kernel rewritten
  as a generator, the threads advance together from barrier to barrier,
  without system threads (see ``cooperative.py``);
* :class:`ThreadedBlock`: one Python thread per GPU thread. Fallback when the
  kernel cannot be rewritten (source not found...).

The :class:`GridExecutor` receives them, indexed by :class:`Execution`.
"""

from __future__ import annotations

import contextlib
import enum
import functools
import itertools
import threading
from abc import ABC, abstractmethod
from typing import (Any, Callable, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence,
                    Tuple)

from ...core.dims import Dim3, Extent3
from ...core.launch import LaunchConfig
from ...lang.runtime import Geometry, activated
from .barrier import BarrierAbortedError, ConditionBarrier
from .cooperative import BarrierCompiler, CooperativeUnavailableError
from .diagnostics import annotate, describe_thread
from .runtime import WARP_SIZE, SharedBlock, ThreadRuntime
from .strategy import BlockStrategy

#: Stack of the Python threads simulating GPU threads (kernels are shallow).
THREAD_STACK_SIZE = 512 * 1024


def _thread_indices(blockdim: Dim3) -> List[Dim3]:
    return [Extent3(x, y, z) for z in range(blockdim.z) for y in range(blockdim.y)
            for x in range(blockdim.x)]


def _block_indices(griddim: Dim3) -> Iterator[Dim3]:
    for z, y, x in itertools.product(range(griddim.z), range(griddim.y), range(griddim.x)):
        yield Extent3(x, y, z)


class SequentialBlock(BlockStrategy):
    """Threads run one after the other (kernels without barriers)."""

    def run(self, kernel, args, runtimes) -> None:
        for runtime in runtimes:
            with activated(runtime):
                try:
                    kernel(*args)
                except Exception as error:
                    annotate(error, describe_thread(runtime))
                    raise


class ThreadedBlock(BlockStrategy):
    """One Python thread per GPU thread (fallback for kernels with barriers not rewritten)."""

    def run(self, kernel, args, runtimes) -> None:
        errors: List[BaseException] = []
        body = functools.partial(_thread_body, functools.partial(kernel, *args), errors)
        with _thread_stack(THREAD_STACK_SIZE):
            threads = [threading.Thread(target=body, args=(r,), daemon=True) for r in runtimes]
            for thread in threads:
                thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]


def _thread_body(call: Callable[[], Any], errors: List[BaseException],
                 runtime: ThreadRuntime) -> None:
    """Run ``call`` as the GPU thread of ``runtime``, recording its error in ``errors``."""
    with activated(runtime):
        try:
            call()
        except BarrierAbortedError:
            pass
        except BaseException as error:
            _record(error, runtime, errors)
        finally:
            runtime.block.barrier.leave(runtime.warp)


def _record(error: BaseException, runtime: ThreadRuntime, errors: List[BaseException]) -> None:
    """Note on ``error`` the thread that raised it, keep it, and release the other threads."""
    annotate(error, describe_thread(runtime))
    errors.append(error)
    runtime.block.barrier.abort()


@contextlib.contextmanager
def _thread_stack(size: int) -> Iterator[None]:
    """Threads started in this context have a stack of ``size`` bytes, if the platform lets."""
    previous = _swapped_stack_size(size)
    try:
        yield
    finally:
        if previous is not None:
            threading.stack_size(previous)


def _swapped_stack_size(size: int) -> Optional[int]:
    """Set the stack size of the new threads: the previous one, or None if it is imposed."""
    previous = threading.stack_size()
    try:
        threading.stack_size(size)
    except (ValueError, RuntimeError):  # size imposed by the platform (iOS...)
        return None
    return previous


class GridRunner(ABC):
    """Runs a kernel on the whole grid of a launch."""

    @abstractmethod
    def run(self, kernel: Callable[..., Any], config: LaunchConfig, args: Sequence[Any]) -> None:
        """Run ``kernel`` on the whole grid of ``config``."""


class Execution(enum.Enum):
    """How the threads of a block run."""

    SEQUENTIAL = "one after the other"
    COOPERATIVE = "together, from barrier to barrier"
    THREADED = "one Python thread per GPU thread"


class BarrierDetector(Protocol):
    """Does a kernel (or a device function it calls) use a barrier?"""

    def __call__(self, function: Callable[..., Any]) -> bool:
        """True if ``function`` synchronizes its threads."""


class GridExecutor(GridRunner):
    """Run a complete launch, block by block.

    :param compiler: cooperative rewriting of kernels with barriers (shared, cached).
    :param strategies: the way to run a block, for each kind of execution.
    :param uses_barrier: detection of the barriers.
    """

    def __init__(self, compiler: BarrierCompiler, strategies: Mapping[Execution, BlockStrategy],
                 uses_barrier: BarrierDetector):
        self._compiler = compiler
        self._strategies = strategies
        self._uses_barrier = uses_barrier

    def plan(self, kernel: Callable[..., Any]) -> Tuple[Callable[..., Any], BlockStrategy]:
        """Function to run and block strategy suited to ``kernel``."""
        if not self._uses_barrier(kernel):
            return kernel, self._strategies[Execution.SEQUENTIAL]
        try:
            return self._compiler.compile(kernel), self._strategies[Execution.COOPERATIVE]
        except CooperativeUnavailableError:
            return kernel, self._strategies[Execution.THREADED]

    def run(self, kernel: Callable[..., Any], config: LaunchConfig, args: Sequence[Any]) -> None:
        body, strategy = self.plan(kernel)
        atomic_lock = threading.Lock()
        threads = _thread_indices(config.blockdim)
        for block_index in _block_indices(config.griddim):
            barrier = ConditionBarrier(len(threads), WARP_SIZE)
            block = SharedBlock(barrier, config.sharedmem)
            runtimes = [ThreadRuntime(self._geometry(t, block_index, config), block,
                                      atomic_lock) for t in threads]
            strategy.run(body, args, runtimes)

    @staticmethod
    def _geometry(thread: Dim3, block: Dim3, config: LaunchConfig) -> Dict[Geometry, Dim3]:
        return {Geometry.THREAD_IDX: thread, Geometry.BLOCK_IDX: block,
                Geometry.BLOCK_DIM: config.blockdim, Geometry.GRID_DIM: config.griddim}
