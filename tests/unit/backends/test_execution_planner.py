"""Choice of the execution of a kernel (unit: the compiler of barriers, the detection of
barriers and the block strategies are mocked)."""

import pytest

from unigpu.backends.sim.cooperative import (
    BarrierCompiler, CooperativeCompiler, CooperativeUnavailableError,
)
from unigpu.backends.sim.planner import (BarrierDetector, Execution, ExecutionPlanner,
                                         KernelPlanner)
from unigpu.backends.sim.strategy import BlockStrategy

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
def planner(compiler, strategies, uses_barrier):
    return ExecutionPlanner(compiler, strategies, uses_barrier)


def test_the_parts_realize_their_interfaces():
    assert issubclass(CooperativeCompiler, BarrierCompiler)
    assert issubclass(ExecutionPlanner, KernelPlanner)


def test_a_kernel_without_barrier_runs_its_threads_one_after_the_other(
        planner, compiler, strategies, uses_barrier):
    assert planner.plan(kernel) == (kernel, strategies[Execution.SEQUENTIAL])
    uses_barrier.assert_called_once_with(kernel)
    compiler.compile.assert_not_called()


def test_a_kernel_with_barriers_runs_as_a_generator(planner, compiler, strategies,
                                                    uses_barrier):
    uses_barrier.return_value = True
    assert planner.plan(kernel) == (compiler.compile.return_value,
                                     strategies[Execution.COOPERATIVE])
    compiler.compile.assert_called_once_with(kernel)


def test_a_kernel_that_cannot_be_rewritten_runs_one_thread_per_gpu_thread(
        planner, compiler, strategies, uses_barrier):
    uses_barrier.return_value = True
    compiler.compile.side_effect = CooperativeUnavailableError("source not found")
    assert planner.plan(kernel) == (kernel, strategies[Execution.THREADED])
