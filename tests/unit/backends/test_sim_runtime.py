"""Primitives of one simulated thread (unit: its block, its barrier, its dimensions, the state
of the memory and the checking of the arrays are mocked)."""

import threading

import numpy as np
import pytest

from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim import runtime as module
from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.runtime import WARP_SIZE, BlockState, SharedBlock, ThreadRuntime
from unigpu.errors import LaunchError
from unigpu.lang.runtime import Geometry, KernelRuntime

from ..dims_doubles import dims
from ..mocks import mock_of, patched


class Checked:
    """What the mocked checking returns: the array and the memory it was given."""

    def __init__(self, array, memory):
        self.array = array
        self.memory = memory


@pytest.fixture(autouse=True)
def checked(monkeypatch):
    return patched(monkeypatch, module, "checked", side_effect=Checked)


@pytest.fixture
def block():
    return mock_of(BlockState, barrier=mock_of(BlockBarrier),
                   dynamic_shared=np.zeros(8, np.uint8), memory=mock_of(MemoryState))


@pytest.fixture
def runtime(block):
    return ThreadRuntime({Geometry.THREAD_IDX: dims(1, 2, 0)}, block, threading.Lock())


def test_the_thread_runtime_realizes_the_kernel_runtime():
    assert issubclass(ThreadRuntime, KernelRuntime) and issubclass(SharedBlock, BlockState)


def test_a_thread_knows_its_position(runtime):
    assert runtime.geometry(Geometry.THREAD_IDX) == (1, 2, 0)


@pytest.mark.parametrize("thread, lane, warp", [
    ((0, 0, 0), 0, 0), ((19, 1, 0), 7, 1), ((19, 3, 0), 15, 2), ((0, 0, 1), 16, 2),
])
def test_the_warps_are_made_of_consecutive_threads(block, thread, lane, warp):
    geometry = {Geometry.THREAD_IDX: dims(*thread), Geometry.BLOCK_DIM: dims(20, 4, 2)}
    runtime = ThreadRuntime(geometry, block, threading.Lock())
    assert (runtime.warpsize(), runtime.laneid(), runtime.warp) == (WARP_SIZE, lane, warp)
    assert WARP_SIZE == 32


def test_the_barriers_are_those_of_the_block(runtime, block):
    block.barrier.wait.return_value = 3
    runtime.syncthreads()
    assert runtime.syncthreads_count(True) == 3
    assert [c.args for c in block.barrier.wait.call_args_list] == [(), (1,)]


def test_the_barrier_of_a_warp_is_that_of_its_threads(block):
    geometry = {Geometry.THREAD_IDX: dims(40, 0, 0), Geometry.BLOCK_DIM: dims(64, 1, 1)}
    ThreadRuntime(geometry, block, threading.Lock()).syncwarp()
    block.barrier.wait_warp.assert_called_once_with(1)
    block.barrier.wait.assert_not_called()


def test_a_shared_array_is_that_of_the_block(runtime, block):
    assert runtime.shared_array((4,), np.dtype(np.float32), "site") is \
        block.shared_array.return_value
    block.shared_array.assert_called_once_with("site", (4,), np.dtype(np.float32))


def test_the_dynamic_shared_memory_is_viewed_with_the_type_of_its_elements(runtime, block):
    view = runtime.dynamic_shared_array(np.dtype(np.int32))
    assert view.memory is block.memory
    assert view.array.shape == (2,) and view.array.dtype == np.int32


def test_the_dynamic_shared_memory_holds_whole_elements(runtime, block):
    block.dynamic_shared = np.zeros(6, np.uint8)
    with pytest.raises(LaunchError, match=r"\(6 bytes\) is not a multiple of the size of a int32"):
        runtime.dynamic_shared_array(np.dtype(np.int32))


def test_a_local_array_is_checked_and_zeroed(runtime, block):
    local = runtime.local_array((2, 2), np.dtype(np.int16))
    array = local.array
    assert local.memory is block.memory
    assert array.shape == (2, 2) and array.dtype == np.int16 and not array.any()


def test_an_atomic_update_returns_the_old_value(runtime):
    values = np.array([5, 6])
    assert runtime.atomic_update(values, 1, lambda old: old * 2) == 6
    assert values.tolist() == [5, 12]


def test_a_shared_block_creates_each_array_once():
    memory = mock_of(MemoryState)
    block = SharedBlock(mock_of(BlockBarrier), 16, memory)
    first = block.shared_array("a", (3,), np.dtype(np.float64))
    assert block.shared_array("a", (3,), np.dtype(np.float64)) is first
    assert block.shared_array("b", (3,), np.dtype(np.float64)) is not first
    assert first.array.shape == (3,) and not first.array.any()
    assert block.dynamic_shared.shape == (16,)
    assert block.memory is memory and first.memory is memory
