"""Warps of the simulator, in a kernel that has its source (cooperative threads) and in the
same one without it (system threads)."""

import numpy as np
import pytest

from unigpu import lang
from unigpu.backends.sim.checked import checked
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.executor import ThreadedBlock
from unigpu.backends.sim.provider import execution_planner, grid_executor
from unigpu.core.launch import LaunchParameters

THREADS = 96

ONE_WARP = """
def one_warp(out):
    tile = lang.shared.array(32, lang.int32)
    if lang.threadIdx.x // lang.warpsize == 1:
        tile[lang.laneid] = lang.threadIdx.x
        lang.syncwarp()
        out[lang.threadIdx.x] = tile[lang.warpsize - 1 - lang.laneid]
"""

POSITION = """
def position(lanes, scaled, total):
    i = lang.threadIdx.x
    lanes[i] = lang.laneid
    scaled[i] = lang.float32(0.5) * lang.laneid + lang.warpsize
    total[i] = lang.syncthreads_count(lang.laneid)
"""


def one_warp(out):
    tile = lang.shared.array(32, lang.int32)
    if lang.threadIdx.x // lang.warpsize == 1:
        tile[lang.laneid] = lang.threadIdx.x
        lang.syncwarp()
        out[lang.threadIdx.x] = tile[lang.warpsize - 1 - lang.laneid]


def position(lanes, scaled, total):
    i = lang.threadIdx.x
    lanes[i] = lang.laneid
    scaled[i] = lang.float32(0.5) * lang.laneid + lang.warpsize
    total[i] = lang.syncthreads_count(lang.laneid)


def next_warp(out, synchronized):
    """Read what the next warp wrote, after a barrier of the block or not."""
    tile = lang.shared.array(96, lang.int32)
    i = lang.threadIdx.x
    tile[i] = i
    lang.syncwarp()
    tile[i] += 1000
    lang.syncwarp()
    if synchronized[0]:
        lang.syncthreads()
    out[i] = tile[(i + lang.warpsize) % lang.blockDim.x]


def without_source(text, name):
    namespace = {"lang": lang}
    exec(text, namespace)
    return namespace[name]


def run(kernel, strategy, *arrays):
    assert isinstance(execution_planner().plan(kernel)[1], strategy)
    grid_executor().run(kernel, LaunchParameters.create((1, THREADS)), [checked(a) for a in arrays])


@pytest.mark.parametrize("kernel, strategy", [
    (one_warp, CooperativeBlock), (without_source(ONE_WARP, "one_warp"), ThreadedBlock)])
def test_a_warp_synchronizes_without_the_others(kernel, strategy):
    out = np.full(THREADS, -1, np.int32)
    run(kernel, strategy, out)
    np.testing.assert_array_equal(out[32:64], np.arange(63, 31, -1))
    assert (out[:32] == -1).all() and (out[64:] == -1).all()


@pytest.mark.parametrize("synchronized", [True, False])
def test_a_missing_barrier_of_the_block_gives_a_wrong_result(synchronized):
    out = np.full(THREADS, -1, np.int32)
    run(next_warp, CooperativeBlock, out, np.array([synchronized]))
    expected = (np.arange(THREADS) + 32) % THREADS + 1000
    assert (out == expected).all() == synchronized


@pytest.mark.parametrize("kernel, strategy", [
    (position, CooperativeBlock), (without_source(POSITION, "position"), ThreadedBlock)])
def test_the_position_in_the_warp_is_used_like_an_integer(kernel, strategy):
    lanes, total = np.zeros(THREADS, np.int32), np.zeros(THREADS, np.int32)
    scaled = np.zeros(THREADS, np.float32)
    run(kernel, strategy, lanes, scaled, total)
    expected = np.arange(THREADS) % 32
    np.testing.assert_array_equal(lanes, expected)
    np.testing.assert_array_equal(scaled, expected * 0.5 + 32)
    assert (total == THREADS - 3).all()  # every lane but those numbered 0
