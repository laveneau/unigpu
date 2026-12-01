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
    """List the threads of a block, x varying first.

    :param blockdim: size of the block.
    :return: value of ``threadIdx`` for each thread, in the order of the warps.
    """
    return [Extent3(x, y, z) for z in range(blockdim.z) for y in range(blockdim.y)
            for x in range(blockdim.x)]


def _block_indices(griddim: Dim3) -> Iterator[Dim3]:
    """Go through the blocks of a grid, x varying first.

    :param griddim: size of the grid.
    :return: value of ``blockIdx`` for each block, in the order of their execution.
    """
    for z, y, x in itertools.product(range(griddim.z), range(griddim.y), range(griddim.x)):
        yield Extent3(x, y, z)


def _kernel_value(arg: Any, memory: MemoryState) -> Any:
    """Convert an argument for the kernel.

    :param arg: NumPy array or scalar.
    :param memory: told when the kernel changes a value of the array.
    :return: the checked view of the array, or the scalar.
    """
    return checked(arg, memory) if isinstance(arg, np.ndarray) else arg


class SequentialBlock(BlockStrategy):
    """Threads run one after the other (kernels without barriers)."""

    def run(self, kernel, args, runtimes) -> None:
        """Call the kernel once per thread. An error receives a note that designates the thread."""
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
        """Start every thread, wait for all of them, then raise the first error."""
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
    """Run a GPU thread in a system thread, and leave the barriers at the end, even after an error.

    :param call: kernel with its arguments.
    :param errors: list that receives the error of the thread, if it has one of its own.
    :param runtime: primitives of the thread.
    """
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
    """Keep the error of a thread, and release the other threads of its block.

    :param error: error, which receives a note that designates the thread.
    :param runtime: primitives of the thread.
    :param errors: list that receives the error.
    """
    annotate(error, describe_thread(runtime))
    errors.append(error)
    runtime.block.barrier.abort()


@contextlib.contextmanager
def _thread_stack(size: int) -> Iterator[None]:
    """Change the stack size of the system threads started in a ``with`` block, if the platform
    lets.

    :param size: size of their stack, in bytes.
    :return: context manager that gives nothing.
    """
    previous = _swapped_stack_size(size)
    try:
        yield
    finally:
        if previous is not None:
            threading.stack_size(previous)


def _swapped_stack_size(size: int) -> Optional[int]:
    """Set the stack size of the new system threads.

    :param size: size in bytes.
    :return: the previous size, or ``None`` if the platform imposes it.
    """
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
        """Run ``kernel`` on the whole grid of ``config``.

        :param kernel: Python function of the kernel.
        :param config: grid, block and shared memory of the launch.
        :param args: NumPy arrays and scalars.
        """


class GridExecutor(GridRunner):
    """Run a complete launch, block by block.

    :param planner: chooses the way to run a kernel.
    """

    def __init__(self, planner: KernelPlanner):
        """Keep the planner, whose caches serve every launch."""
        self._planner = planner

    def run(self, kernel: Callable[..., Any], config: LaunchConfig, args: Sequence[Any]) -> None:
        """Run the blocks one after the other. The whole launch shares the state of its memory and
        the lock of the atomic operations; each block has its own barriers."""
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
        """Gather the values of the position primitives of a thread.

        :param thread: value of ``threadIdx``.
        :param block: value of ``blockIdx``.
        :param config: gives the sizes of the block and of the grid.
        :return: value of each primitive.
        """
        return {Geometry.THREAD_IDX: thread, Geometry.BLOCK_IDX: block,
                Geometry.BLOCK_DIM: config.blockdim, Geometry.GRID_DIM: config.griddim}
