"""Small modules of the core: dimensions, launch, options, report (unit: the
characteristics of the device are mocked)."""

import pytest

from unigpu.core.device import DeviceInfo
from unigpu.core.dims import Dim3, Extent3, normalize_dim
from unigpu.core.launch import DEFAULT_FORALL_BLOCK, LaunchParameters, forall_dims
from unigpu.core.options import JitSettings
from unigpu.core.report import format_bytes
from unigpu.errors import LaunchError

from ..mocks import mock_of


def test_a_triple_of_extents_is_a_tuple_with_named_axes():
    extent = Extent3(4, 2)
    assert isinstance(extent, Dim3) and extent == (4, 2, 1) and hash(extent) == hash((4, 2, 1))
    assert (extent.x, extent.y, extent.z, extent.size) == (4, 2, 1, 8)


@pytest.mark.parametrize("value, expected", [
    (8, Extent3(8, 1, 1)), ((2, 3), Extent3(2, 3, 1)), ([1, 2, 3], Extent3(1, 2, 3)),
])
def test_normalize_dim(value, expected):
    assert normalize_dim(value, "x") == expected
    assert expected.size == expected.x * expected.y * expected.z


@pytest.mark.parametrize("value, message", [
    ("abc", "integer"), (None, "integer"), ((1.5, "x"), "integer"), ((), "1 to 3"),
    ((1, 2, 3, 4), "1 to 3"), (0, "positive"), ((4, -1), "positive"),
])
def test_normalize_dim_errors(value, message):
    with pytest.raises(LaunchError, match=message):
        normalize_dim(value, "the grid")


def test_launch_config_validation():
    config = LaunchParameters.create((4, (8, 8)), stream=0, sharedmem=128)
    assert config.threads_per_block == 64 and config.griddim == Extent3(4)
    for bad in (-1, 1.5, True):
        with pytest.raises(LaunchError, match="bytes"):
            LaunchParameters.create((1, 1), sharedmem=bad)


def test_launch_config_check_against_device():
    info = mock_of(DeviceInfo, name="Fake", max_threads_per_block=256,
                   max_block_dims=Extent3(1024, 1024, 64), shared_memory_per_block=1024)
    LaunchParameters.create((1, 256), sharedmem=1024).check(info)
    with pytest.raises(LaunchError, match="at most 256"):
        LaunchParameters.create((1, 512)).check(info)
    with pytest.raises(LaunchError, match="axis z"):
        LaunchParameters.create((1, (1, 1, 128))).check(info)
    with pytest.raises(LaunchError, match="shared memory"):
        LaunchParameters.create((1, 1), sharedmem=2048).check(info)


def test_forall_dims():
    assert forall_dims(1000, 0, 1024) == (Extent3(4), Extent3(DEFAULT_FORALL_BLOCK))
    assert forall_dims(10, 32, 1024) == (Extent3(1), Extent3(32))
    assert forall_dims(0, 0, 64) == (Extent3(1), Extent3(64))
    with pytest.raises(LaunchError):
        forall_dims(-1, 0, 64)


def test_jit_options():
    options = JitSettings.from_kwargs({"fastmath": True, "link": ["a.cu"]})
    assert options.fastmath and options.link == ("a.cu",)
    assert options.changed() == {"fastmath": True, "link": ("a.cu",)}
    assert JitSettings().changed() == {}
    with pytest.raises(TypeError, match="unknown"):
        JitSettings.from_kwargs({"turbo": True})


@pytest.mark.parametrize("nbytes, expected", [
    (0, "?"), (512, "512 B"), (2048, "2.0 KiB"), (3 << 30, "3.0 GiB"), (5 << 50, "5120.0 TiB"),
])
def test_format_bytes(nbytes, expected):
    assert format_bytes(nbytes) == expected
