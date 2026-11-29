"""Execution of a grid of blocks in the simulator.

Three strategies to run a block (Strategy pattern):

* :class:`SequentialBlock`: the threads run one after the other. For the kernels
  without barriers, and without ``while`` loops whose progress is followed: the
  fastest;
* :class:`~unigpu.backends.sim.cooperative_block.CooperativeBlock`: kernel rewritten
  as a generator, the threads advance together from barrier to barrier,
  without system threads. The only one that detects the deadlocks of the loops;
* :class:`ThreadedBlock`: one Python thread per GPU thread. Fallback when the
  kernel cannot be rewritten (source not found...).

The :class:`~unigpu.backends.sim.planner.KernelPlanner` chooses one for each kernel.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np

from ...core.dims import Dim3, Extent3
from ...core.launch import LaunchConfig
from ...lang.runtime import Geometry, activated
from .barrier import BarrierAbortedError, ConditionBarrier
from .checked import MemoryState, NumberedMemory, checked
from .diagnostics import annotate, describe_thread
from .planner import KernelPlanner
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


def _kernel_value(arg: Any, memory: MemoryState) -> Any:
    """What the kernel gets for ``arg``: its checked view, if it is an array."""
    return checked(arg, memory) if isinstance(arg, np.ndarray) else arg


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


class GridExecutor(GridRunner):
    """Run a complete launch, block by block.

    :param planner: chooses the way to run a kernel.
    """

    def __init__(self, planner: KernelPlanner):
        self._planner = planner

    def run(self, kernel: Callable[..., Any], config: LaunchConfig, args: Sequence[Any]) -> None:
        body, strategy = self._planner.plan(kernel)
        memory, atomic_lock = NumberedMemory(), threading.Lock()
        values = [_kernel_value(arg, memory) for arg in args]
        threads = _thread_indices(config.blockdim)
        for block_index in _block_indices(config.griddim):
            block = SharedBlock(ConditionBarrier(len(threads), WARP_SIZE), config.sharedmem,
                                memory)
            strategy.run(body, values, [
                ThreadRuntime(self._geometry(thread, block_index, config), block, atomic_lock)
                for thread in threads])

    @staticmethod
    def _geometry(thread: Dim3, block: Dim3, config: LaunchConfig) -> Dict[Geometry, Dim3]:
        return {Geometry.THREAD_IDX: thread, Geometry.BLOCK_IDX: block,
                Geometry.BLOCK_DIM: config.blockdim, Geometry.GRID_DIM: config.griddim}
