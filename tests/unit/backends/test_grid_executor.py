"""Execution of a grid by the simulator (unit: the compiler of barriers, the detection of
barriers, the block strategies, the dimensions, the barriers, the shared blocks and the
runtimes are mocked)."""

import pytest

from unigpu.backends.sim.cooperative import (
    BarrierCompiler, CooperativeCompiler, CooperativeUnavailableError,
)
from unigpu.backends.sim import executor as executor_module
from unigpu.backends.sim.executor import BarrierDetector, Execution, GridExecutor
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.core.launch import LaunchConfig
from unigpu.lang.runtime import Geometry

from ..dims_doubles import dims
from ..mocks import function_of, mock_of, patched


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


@pytest.fixture
def block_parts(monkeypatch):
    """The indices, the barriers, the shared blocks and the runtimes are mocks: the indices are
    plain tuples and each runtime shows its geometry."""
    patched(monkeypatch, executor_module, "Extent3", side_effect=lambda x, y, z: (x, y, z))
    barrier = patched(monkeypatch, executor_module, "ConditionBarrier")
    block = patched(monkeypatch, executor_module, "SharedBlock")
    runtime = patched(monkeypatch, executor_module, "ThreadRuntime",
                      side_effect=lambda geometry, shared, lock: geometry)
    return barrier, block, runtime


def test_each_block_runs_its_threads_with_their_geometry(executor, strategies, block_parts):
    barrier, block, runtime = block_parts
    config = mock_of(LaunchConfig, griddim=dims(2, 1, 1), blockdim=dims(3, 1, 1), sharedmem=64)
    executor.run(kernel, config, ["args"])
    sequential = strategies[Execution.SEQUENTIAL]
    assert [c.args[:2] for c in sequential.run.call_args_list] == [(kernel, ["args"])] * 2
    geometries = [c.args[2] for c in sequential.run.call_args_list]
    assert [[g[Geometry.BLOCK_IDX] for g in block] for block in geometries] == \
        [[(0, 0, 0)] * 3, [(1, 0, 0)] * 3]
    assert [g[Geometry.THREAD_IDX] for g in geometries[1]] == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    assert all(g[Geometry.BLOCK_DIM] is config.blockdim and g[Geometry.GRID_DIM] is config.griddim
               for g in geometries[0])
    assert barrier.call_args_list == [((3, executor_module.WARP_SIZE),)] * 2
    assert block.call_args_list == [((barrier.return_value, 64),)] * 2
    (_, shared, lock), _ = runtime.call_args
    assert shared is block.return_value and all(
        c.args[2] is lock for c in runtime.call_args_list)
