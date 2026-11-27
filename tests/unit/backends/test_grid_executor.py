"""Execution of a grid by the simulator (unit: the compiler of barriers, the detection of
barriers and the block strategies are mocked)."""

import pytest

from unigpu.backends.sim.cooperative import (
    BarrierCompiler, CooperativeCompiler, CooperativeUnavailableError,
)
from unigpu.backends.sim.executor import BarrierDetector, Execution, GridExecutor
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.core.dims import Extent3
from unigpu.core.launch import LaunchConfig
from unigpu.lang.runtime import Geometry

from ..mocks import function_of, mock_of


def kernel(a):
    a[0] = 1


@pytest.fixture
def compiler():
    return mock_of(BarrierCompiler)


@pytest.fixture
def strategies():
    return {execution: mock_of(BlockStrategy) for execution in Execution}


@pytest.fixture
def uses_barrier():
    detector = function_of(BarrierDetector)
    detector.return_value = False
    return detector


@pytest.fixture
def executor(compiler, strategies, uses_barrier):
    return GridExecutor(compiler, strategies, uses_barrier)


def test_the_cooperative_compiler_is_a_barrier_compiler():
    assert issubclass(CooperativeCompiler, BarrierCompiler)


def test_a_kernel_without_barrier_runs_its_threads_one_after_the_other(
        executor, compiler, strategies, uses_barrier):
    assert executor.plan(kernel) == (kernel, strategies[Execution.SEQUENTIAL])
    uses_barrier.assert_called_once_with(kernel)
    compiler.compile.assert_not_called()


def test_a_kernel_with_barriers_runs_as_a_generator(executor, compiler, strategies,
                                                    uses_barrier):
    uses_barrier.return_value = True
    assert executor.plan(kernel) == (compiler.compile.return_value,
                                     strategies[Execution.COOPERATIVE])
    compiler.compile.assert_called_once_with(kernel)


def test_a_kernel_that_cannot_be_rewritten_runs_one_thread_per_gpu_thread(
        executor, compiler, strategies, uses_barrier):
    uses_barrier.return_value = True
    compiler.compile.side_effect = CooperativeUnavailableError("source not found")
    assert executor.plan(kernel) == (kernel, strategies[Execution.THREADED])


def test_each_block_runs_its_threads_with_their_geometry(executor, strategies):
    config = mock_of(LaunchConfig, griddim=Extent3(2, 1, 1), blockdim=Extent3(3, 1, 1),
                     sharedmem=0)
    executor.run(kernel, config, ["args"])
    sequential = strategies[Execution.SEQUENTIAL]
    assert [c.args[:2] for c in sequential.run.call_args_list] == [(kernel, ["args"])] * 2
    blocks = [[runtime.geometry(Geometry.BLOCK_IDX) for runtime in c.args[2]]
              for c in sequential.run.call_args_list]
    threads = [runtime.geometry(Geometry.THREAD_IDX)
               for runtime in sequential.run.call_args_list[1].args[2]]
    assert blocks == [[Extent3(0, 0, 0)] * 3, [Extent3(1, 0, 0)] * 3]
    assert threads == [Extent3(0, 0, 0), Extent3(1, 0, 0), Extent3(2, 0, 0)]
