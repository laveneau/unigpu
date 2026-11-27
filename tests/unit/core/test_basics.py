"""Small modules of the core: dimensions, launch, options, cache, report."""

import gc

import pytest

from unigpu.core.cache import CompilationCache
from unigpu.core.dims import Dim3, normalize_dim
from unigpu.core.launch import DEFAULT_FORALL_BLOCK, LaunchConfig, forall_dims
from unigpu.core.options import JitOptions
from unigpu.core.report import format_bytes
from unigpu.errors import LaunchError

from fakes.platforms import make_info


@pytest.mark.parametrize("value, expected", [
    (8, Dim3(8, 1, 1)), ((2, 3), Dim3(2, 3, 1)), ([1, 2, 3], Dim3(1, 2, 3)),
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
    config = LaunchConfig.create(4, (8, 8), stream=0, sharedmem=128)
    assert config.threads_per_block == 64 and config.griddim == Dim3(4)
    for bad in (-1, 1.5, True):
        with pytest.raises(LaunchError, match="bytes"):
            LaunchConfig.create(1, 1, sharedmem=bad)


def test_launch_config_check_against_device():
    info = make_info(max_threads=256, shared=1024)
    LaunchConfig.create(1, 256, sharedmem=1024).check(info)
    with pytest.raises(LaunchError, match="at most 256"):
        LaunchConfig.create(1, 512).check(info)
    with pytest.raises(LaunchError, match="axis z"):
        LaunchConfig.create(1, (1, 1, 128)).check(info)
    with pytest.raises(LaunchError, match="shared memory"):
        LaunchConfig.create(1, 1, sharedmem=2048).check(info)


def test_forall_dims():
    assert forall_dims(1000, 0, 1024) == (Dim3(4), Dim3(DEFAULT_FORALL_BLOCK))
    assert forall_dims(10, 32, 1024) == (Dim3(1), Dim3(32))
    assert forall_dims(0, 0, 64) == (Dim3(1), Dim3(64))
    with pytest.raises(LaunchError):
        forall_dims(-1, 0, 64)


def test_jit_options():
    options = JitOptions.from_kwargs({"fastmath": True, "link": ["a.cu"]})
    assert options.fastmath and options.link == ("a.cu",)
    assert options.changed() == {"fastmath": True, "link": ("a.cu",)}
    assert JitOptions().changed() == {}
    with pytest.raises(TypeError, match="unknown"):
        JitOptions.from_kwargs({"turbo": True})


def test_compilation_cache():
    cache = CompilationCache()

    class Owner:
        pass

    owner, calls = Owner(), []
    first = cache.get_or_compile(owner, "k", lambda: calls.append(1) or "compiled")
    second = cache.get_or_compile(owner, "k", lambda: calls.append(2) or "other")
    assert first == second == "compiled" and calls == [1] and len(cache) == 1
    del owner
    gc.collect()
    assert len(cache) == 0


@pytest.mark.parametrize("nbytes, expected", [
    (0, "?"), (512, "512 B"), (2048, "2.0 KiB"), (3 << 30, "3.0 GiB"), (5 << 50, "5120.0 TiB"),
])
def test_format_bytes(nbytes, expected):
    assert format_bytes(nbytes) == expected
