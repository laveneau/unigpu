"""Execution of a grid by the simulator (unit: the planner, the block strategy, the
dimensions, the barriers, the memory, the checking of the arrays, the shared blocks and the
runtimes are mocked)."""

import numpy as np
import pytest

from unigpu.backends.sim import executor as executor_module
from unigpu.backends.sim.executor import GridExecutor
from unigpu.backends.sim.planner import KernelPlanner
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.core.launch import LaunchConfig
from unigpu.lang.runtime import Geometry

from ..dims_doubles import dims
from ..mocks import mock_of, patched


def kernel(a):
    a[0] = 1


@pytest.fixture
def strategy():
    return mock_of(BlockStrategy)


@pytest.fixture
def executor(strategy):
    planner = mock_of(KernelPlanner)
    planner.plan.side_effect = lambda function: (f"{function.__name__} planned", strategy)
    return GridExecutor(planner)


@pytest.fixture
def block_parts(monkeypatch):
    """The indices, the barriers, the shared blocks and the runtimes are mocks: the indices are
    plain tuples and each runtime shows its geometry."""
    patched(monkeypatch, executor_module, "Extent3", side_effect=lambda x, y, z: (x, y, z))
    memory = patched(monkeypatch, executor_module, "NumberedMemory")
    barrier = patched(monkeypatch, executor_module, "ConditionBarrier")
    block = patched(monkeypatch, executor_module, "SharedBlock")
    runtime = patched(monkeypatch, executor_module, "ThreadRuntime",
                      side_effect=lambda geometry, shared, lock: geometry)
    return memory, barrier, block, runtime


def test_each_block_runs_its_threads_with_their_geometry(executor, strategy, block_parts):
    memory, barrier, block, runtime = block_parts
    config = mock_of(LaunchConfig, griddim=dims(2, 1, 1), blockdim=dims(3, 1, 1), sharedmem=64)
    executor.run(kernel, config, ["args"])
    assert [c.args[:2] for c in strategy.run.call_args_list] == [
        ("kernel planned", ["args"])] * 2
    geometries = [c.args[2] for c in strategy.run.call_args_list]
    assert [[g[Geometry.BLOCK_IDX] for g in block] for block in geometries] == \
        [[(0, 0, 0)] * 3, [(1, 0, 0)] * 3]
    assert [g[Geometry.THREAD_IDX] for g in geometries[1]] == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    assert all(g[Geometry.BLOCK_DIM] is config.blockdim and g[Geometry.GRID_DIM] is config.griddim
               for g in geometries[0])
    assert barrier.call_args_list == [((3, executor_module.WARP_SIZE),)] * 2
    memory.assert_called_once_with()
    assert block.call_args_list == [((barrier.return_value, 64, memory.return_value),)] * 2
    (_, shared, lock), _ = runtime.call_args
    assert shared is block.return_value and all(
        c.args[2] is lock for c in runtime.call_args_list)


def test_the_kernel_gets_checked_arrays_in_the_memory_of_the_launch(
        executor, strategy, block_parts, monkeypatch):
    checked = patched(monkeypatch, executor_module, "checked")
    memory, array = block_parts[0], np.zeros(2)
    config = mock_of(LaunchConfig, griddim=dims(1, 1, 1), blockdim=dims(1, 1, 1), sharedmem=0)
    executor.run(kernel, config, [array, 3])
    checked.assert_called_once_with(array, memory.return_value)
    assert strategy.run.call_args.args[1] == [checked.return_value, 3]
