"""The kernels of the self-test, run as Python functions for one thread (unit: the
primitives of the kernel language and the device functions are mocked)."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from unigpu import selftest
from unigpu.selftest import BLOCK, WEIGHTS


@pytest.fixture
def primitives(monkeypatch):
    """The primitives seen by the kernels: the thread is the second of the first block."""
    names = {"grid": Mock(return_value=1), "gridsize": Mock(return_value=4),
             "threadIdx": SimpleNamespace(x=1), "syncthreads": Mock(),
             "syncthreads_count": Mock(return_value=7), "shared": Mock(), "const": Mock(),
             "atomic": Mock()}
    for name, primitive in names.items():
        monkeypatch.setattr(selftest, name, primitive)
    return SimpleNamespace(**names)


def outside(primitives, index):
    """The thread is beyond the data, at ``index``."""
    primitives.grid.return_value = index


def run(kernel, *args):
    getattr(selftest, kernel).py_func(*args)
    return args[-1]


def test_a_vector_addition_adds_the_elements_of_its_thread(primitives):
    out = run("_vector_add", np.float32([1, 2, 3]), np.float32([10, 20, 30]), np.zeros(3))
    assert out.tolist() == [0, 22, 0]
    primitives.grid.assert_called_once_with(1)


def test_a_vector_addition_stops_at_the_end_of_the_data(primitives):
    outside(primitives, 3)
    assert run("_vector_add", np.ones(3), np.ones(3), np.zeros(3)).tolist() == [0, 0, 0]


@pytest.mark.parametrize("position, written", [((3, 1), 103), ((4, 1), 0), ((3, 2), 0)])
def test_a_2d_grid_writes_its_position_within_the_array(primitives, position, written):
    primitives.grid.return_value = position
    out = run("_grid_2d", np.zeros((2, 4), np.int32))
    assert out.sum() == written and primitives.grid.call_args == call(2)


@pytest.mark.parametrize("tid, first", [(0, 1 + 32 + 16 + 8 + 4 + 2 + 1), (40, 1)])
def test_a_block_is_summed_by_halves(primitives, tid, first):
    cache = np.arange(BLOCK, dtype=np.float32)
    cache[0] = 1
    selftest._sum_in_block(cache, tid)
    assert cache[0] == first and primitives.syncthreads.call_count == 6


@pytest.fixture
def cache(primitives):
    cache = np.full(BLOCK, 5, np.float32)
    primitives.shared.array.return_value = cache
    return cache


@pytest.fixture
def block_sum(monkeypatch):
    sum_in_block = Mock()
    monkeypatch.setattr(selftest, "_sum_in_block", sum_in_block)
    return sum_in_block


def test_a_block_sum_caches_its_element_then_sums_the_block(primitives, cache, block_sum):
    run("_block_sum", np.float32([3, 4]), np.zeros(1))
    primitives.shared.array.assert_called_once_with(BLOCK, np.float32)
    assert cache[1] == 4 and primitives.syncthreads.call_count == 1
    block_sum.assert_called_once_with(cache, 1)


def test_a_thread_beyond_the_data_caches_zero(primitives, cache, block_sum):
    outside(primitives, 2)
    run("_block_sum", np.float32([3, 4]), np.zeros(1))
    assert cache[1] == 0


def test_the_first_thread_of_a_block_writes_its_sum(primitives, cache, block_sum):
    primitives.threadIdx.x, primitives.grid.return_value = 0, BLOCK
    block_sum.side_effect = lambda values, tid: values.__setitem__(0, 42)
    assert run("_block_sum", np.ones(2 * BLOCK), np.zeros(2)).tolist() == [0, 42]


def test_a_histogram_counts_every_gridsize_th_element(primitives):
    data, hist = np.arange(10, dtype=np.int32), np.zeros(8, np.int32)
    run("_histogram", data, hist)
    assert primitives.atomic.add.call_args_list == [call(hist, d, 1) for d in (1, 5, 9)]


@pytest.mark.parametrize("index, added", [(1, [2.5]), (2, [])])
def test_a_float_sum_adds_the_element_of_its_thread(primitives, index, added):
    values, total = np.float32([1, 2.5]), np.zeros(1, np.float32)
    outside(primitives, index)
    run("_float_sum", values, total)
    assert primitives.atomic.add.call_args_list == [call(total, 0, a) for a in added]


def test_a_device_function_squares_its_argument():
    assert selftest._squared(3) == 9


def test_a_kernel_calls_the_device_function(primitives, monkeypatch):
    monkeypatch.setattr(selftest, "_squared", Mock(return_value=16))
    assert run("_device_call", np.float32([1, 4]), np.zeros(2)).tolist() == [0, 17]
    selftest._squared.assert_called_once_with(4)


def test_a_device_function_is_called_within_the_data(primitives, monkeypatch):
    monkeypatch.setattr(selftest, "_squared", Mock())
    outside(primitives, 2)
    run("_device_call", np.float32([1, 4]), np.zeros(2))
    selftest._squared.assert_not_called()


def test_the_dynamic_shared_memory_reverses_the_block(primitives):
    buffer = np.float32([10, 11, 12, 13])
    primitives.shared.array.return_value = buffer
    out = run("_dynamic_reverse", np.float32([0, 7, 0, 0]), np.zeros(4))
    primitives.shared.array.assert_called_once_with(0, np.float32)
    assert buffer[1] == 7 and out[1] == 12 and primitives.syncthreads.call_count == 1


def test_a_smoothing_weighs_the_neighbours_with_constants(primitives):
    primitives.const.array_like.return_value = np.float32([1, 10, 100])
    out = run("_smooth", np.float32([1, 2, 3]), np.zeros(3))
    primitives.const.array_like.assert_called_once_with(WEIGHTS)
    assert out.tolist() == [0, 321, 0]


@pytest.mark.parametrize("index", [0, 2])
def test_a_smoothing_skips_the_edges(primitives, index):
    primitives.const.array_like.return_value = WEIGHTS
    outside(primitives, index)
    assert run("_smooth", np.ones(3), np.zeros(3)).tolist() == [0, 0, 0]


@pytest.mark.parametrize("value, vote", [(2.0, 1), (-2.0, 0)])
def test_a_vote_counts_the_positive_values_of_the_block(primitives, value, vote):
    primitives.threadIdx.x = 0
    counts = run("_vote", np.float32([0, value]), np.zeros(1, np.int32))
    primitives.syncthreads_count.assert_called_once_with(vote)
    assert counts.tolist() == [7]


def test_only_the_first_thread_writes_the_vote(primitives):
    assert run("_vote", np.float32([0, 1]), np.zeros(1, np.int32)).tolist() == [0]


def test_the_math_functions_apply_to_the_element_of_the_thread(primitives):
    out = run("_maths", np.float32([0, 4]), np.zeros(2))
    assert out[0] == 0 and out[1] == pytest.approx(2 + math.exp(-4) + math.sin(4))


def test_the_math_functions_stop_at_the_end_of_the_data(primitives):
    outside(primitives, 2)
    assert run("_maths", np.float32([0, 4]), np.zeros(2)).tolist() == [0, 0]
