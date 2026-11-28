"""Configuration of a kernel launch (unit: the dimensions, their normalization and the
characteristics of the device are mocked)."""

import pytest

from unigpu.core import launch
from unigpu.core.device import DeviceInfo
from unigpu.core.dims import Dim3
from unigpu.core.launch import DEFAULT_FORALL_BLOCK, LaunchParameters, forall_dims
from unigpu.errors import LaunchError

from ..mocks import mock_of, patched


def dim(x, y=1, z=1):
    extents = mock_of(Dim3, x=x, y=y, z=z, size=x * y * z)
    extents.__iter__.side_effect = lambda: iter((x, y, z))
    return extents


def test_a_launch_normalizes_its_grid_and_its_block(monkeypatch):
    grid, block = dim(4), dim(8, 8)
    normalize = patched(monkeypatch, launch, "normalize_dim", side_effect=[grid, block])
    config = LaunchParameters.create((4, (8, 8)), stream="stream", sharedmem=128)
    assert (config.griddim, config.blockdim, config.stream, config.sharedmem) == \
        (grid, block, "stream", 128)
    assert [c.args for c in normalize.call_args_list] == [(4, "the grid size"),
                                                         ((8, 8), "the block size")]


@pytest.mark.parametrize("sharedmem", [-1, 1.5, True])
def test_the_shared_memory_is_a_number_of_bytes(sharedmem):
    with pytest.raises(LaunchError, match="bytes"):
        LaunchParameters.create((1, 1), sharedmem=sharedmem)


def test_the_threads_of_a_block_are_counted():
    assert LaunchParameters(dim(4), dim(8, 8)).threads_per_block == 64


def gpu():
    return mock_of(DeviceInfo, name="Fake", max_threads_per_block=256,
                   max_block_dims=dim(1024, 1024, 64), shared_memory_per_block=1024)


def test_a_launch_within_the_limits_of_the_device_is_accepted():
    LaunchParameters(dim(1), dim(256), sharedmem=1024).check(gpu())


@pytest.mark.parametrize("block, sharedmem, message", [
    (dim(512), 0, r"block \(512, 1, 1\) too large for Fake: at most 256"),
    (dim(1, 1, 128), 0, "axis z: 128 > 64 for Fake"),
    (dim(1), 2048, "2048 bytes of shared memory requested, 1024 available"),
])
def test_a_launch_beyond_the_limits_of_the_device_is_refused(block, sharedmem, message):
    with pytest.raises(LaunchError, match=message):
        LaunchParameters(dim(1), block, sharedmem=sharedmem).check(gpu())


def test_the_shared_memory_is_not_checked_if_its_limit_is_unknown():
    info = gpu()
    info.shared_memory_per_block = 0
    LaunchParameters(dim(1), dim(1), sharedmem=1 << 20).check(info)


@pytest.mark.parametrize("ntasks, tpb, blocks, block", [
    (1000, 0, 4, DEFAULT_FORALL_BLOCK), (10, 32, 1, 32), (0, 0, 1, 64)])
def test_forall_covers_the_tasks_with_blocks(monkeypatch, ntasks, tpb, blocks, block):
    triple = patched(monkeypatch, launch, "Extent3", side_effect=lambda n: ("extents", n))
    assert forall_dims(ntasks, tpb, 64 if ntasks == 0 else 1024) == \
        (("extents", blocks), ("extents", block))
    assert triple.call_count == 2


@pytest.mark.parametrize("ntasks, tpb", [(-1, 0), (1, -1)])
def test_forall_needs_positive_counts(ntasks, tpb):
    with pytest.raises(LaunchError, match="positive"):
        forall_dims(ntasks, tpb, 64)
