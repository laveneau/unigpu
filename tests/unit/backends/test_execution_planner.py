"""Choice of the execution of a kernel (unit: the compilers, the detection of the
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
def compilers():
    """Two compilers, the preferred one first."""
    return [mock_of(BarrierCompiler), mock_of(BarrierCompiler)]


@pytest.fixture
def strategies():
    return {execution: mock_of(BlockStrategy) for execution in Execution}


@pytest.fixture
def uses_barrier():
    return function_of(BarrierDetector)


@pytest.fixture
def planner(compilers, strategies, uses_barrier):
    return ExecutionPlanner(compilers, strategies, uses_barrier)


def refuse(*compilers):
    for compiler in compilers:
        compiler.compile.side_effect = CooperativeUnavailableError("source not found")


def test_the_parts_realize_their_interfaces():
    assert issubclass(CooperativeCompiler, BarrierCompiler)
    assert issubclass(ExecutionPlanner, KernelPlanner)


def test_a_kernel_that_stops_runs_as_a_generator(planner, compilers, strategies):
    preferred, other = compilers
    assert planner.plan(kernel) == (preferred.compile.return_value,
                                    strategies[Execution.COOPERATIVE])
    preferred.compile.assert_called_once_with(kernel)
    other.compile.assert_not_called()


def test_a_kernel_refused_by_a_compiler_is_given_to_the_next_one(planner, compilers,
                                                                 strategies):
    refuse(compilers[0])
    assert planner.plan(kernel) == (compilers[1].compile.return_value,
                                    strategies[Execution.COOPERATIVE])
    compilers[1].compile.assert_called_once_with(kernel)


@pytest.mark.parametrize("barrier, execution", [
    (False, Execution.SEQUENTIAL), (True, Execution.THREADED)])
def test_a_kernel_refused_by_every_compiler_runs_according_to_its_barriers(
        planner, compilers, strategies, uses_barrier, barrier, execution):
    refuse(*compilers)
    uses_barrier.return_value = barrier
    assert planner.plan(kernel) == (kernel, strategies[execution])
    uses_barrier.assert_called_once_with(kernel)
