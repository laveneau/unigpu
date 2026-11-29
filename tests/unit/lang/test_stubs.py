"""Language primitives: delegation to the active runtime and semantics of atomics (unit: the
runtime is a fake that records the calls, the dimensions it gives are mocked)."""

import math
import numbers
import threading

import numpy as np
import pytest

import unigpu as gpu
from unigpu.core.dims import Dim3
from unigpu.errors import KernelContextError
from unigpu.lang import ATOMIC_UPDATES, Geometry, KernelRuntime, stubs
from unigpu.lang.stubs import GeometryStub, Namespace, PrimitiveGroup, RuntimeGeometry

from ..mocks import mock_of, patched, realizes


def dim(x, y, z):
    extents = mock_of(Dim3, x=x, y=y, z=z, size=x * y * z)
    extents.__getitem__.side_effect = (x, y, z).__getitem__
    return extents


class RecordingRuntime(KernelRuntime):
    """Fake runtime recording the calls."""

    def __init__(self):
        self.values = {Geometry.THREAD_IDX: dim(1, 2, 0), Geometry.BLOCK_IDX: dim(3, 1, 0),
                       Geometry.BLOCK_DIM: dim(4, 5, 1), Geometry.GRID_DIM: dim(6, 7, 1)}
        self.calls = []
        self.lock = threading.Lock()

    def geometry(self, kind):
        return self.values[kind]

    def warpsize(self):
        return 32

    def laneid(self):
        return 7

    def syncthreads(self):
        self.calls.append("sync")

    def syncwarp(self):
        self.calls.append("syncwarp")

    def syncthreads_count(self, predicate):
        self.calls.append(("count", predicate))
        return 20 if predicate else 0

    def shared_array(self, shape, dtype, site):
        self.calls.append(("shared", shape, dtype, site))
        return np.zeros(shape, dtype)

    def dynamic_shared_array(self, dtype):
        self.calls.append(("dynamic", dtype))
        return np.zeros(4, dtype)

    def local_array(self, shape, dtype):
        self.calls.append(("local", shape, dtype))
        return np.zeros(shape, dtype)

    def atomic_update(self, ary, index, update):
        with self.lock:
            old = ary[index]
            ary[index] = update(old)
            return old


@pytest.fixture
def runtime(monkeypatch):
    """The runtime of the kernel being run."""
    rt = RecordingRuntime()
    patched(monkeypatch, stubs, "current_runtime", return_value=rt)
    return rt


def test_primitives_require_a_kernel(monkeypatch):
    patched(monkeypatch, stubs, "current_runtime", side_effect=KernelContextError("no kernel"))
    with pytest.raises(KernelContextError):
        gpu.syncthreads()
    assert repr(gpu.threadIdx) == "unigpu.threadIdx" and repr(gpu.atomic) == "unigpu.atomic"


def test_geometry(runtime):
    assert (gpu.threadIdx.x, gpu.threadIdx.y, gpu.threadIdx.z) == (1, 2, 0)
    assert gpu.blockIdx.x == 3 and gpu.blockDim.y == 5 and gpu.gridDim.x == 6
    assert gpu.grid(1) == 3 * 4 + 1
    assert gpu.grid(2) == (13, 1 * 5 + 2)
    assert gpu.gridsize(1) == 24 and gpu.gridsize(3) == (24, 35, 1)


def test_synchronization(runtime):
    gpu.syncthreads()
    assert gpu.syncthreads_count(1) == 20 and gpu.syncthreads_count(np.uint8(3)) == 20
    assert gpu.syncthreads_and(1) == 1 and gpu.syncthreads_and(0) == 0
    assert gpu.syncthreads_or(np.int64(2)) == 1 and gpu.syncthreads_or(0) == 0
    assert runtime.calls[0] == "sync" and ("count", True) in runtime.calls


def test_the_barrier_of_the_warp_is_that_of_the_runtime(runtime):
    stubs.syncwarp()
    assert runtime.calls == ["syncwarp"]


def test_the_position_in_the_warp_is_read_from_the_runtime(runtime):
    assert stubs.read_warpsize() == 32 and stubs.read_laneid() == 7


def test_the_position_in_the_warp_is_made_of_integers_that_need_no_call():
    assert isinstance(stubs.warpsize, numbers.Integral)
    assert isinstance(stubs.laneid, numbers.Integral)
    assert (repr(stubs.warpsize), repr(stubs.laneid)) == ("unigpu.warpsize", "unigpu.laneid")


def test_a_vote_predicate_may_be_any_integral_number():
    predicate = mock_of(numbers.Integral)
    stubs.check_predicate("syncthreads_count", predicate)


@pytest.mark.parametrize("predicate", [True, np.bool_(False), 1.5, "oui"])
@pytest.mark.parametrize("vote", [gpu.syncthreads_count, gpu.syncthreads_and,
                                  gpu.syncthreads_or])
def test_vote_predicates_must_be_integers_like_in_numba(runtime, vote, predicate):
    with pytest.raises(TypeError, match=r"int\(condition\)"):
        vote(predicate)


def test_memory_namespaces(runtime):
    tile = gpu.shared.array((2, 3), gpu.float32)
    assert tile.shape == (2, 3)
    kind, shape, dtype, site = runtime.calls[-1]
    assert (kind, shape, dtype) == ("shared", (2, 3), np.float32) and site[0].co_name == \
        "test_memory_namespaces"
    gpu.shared.array(0, gpu.int32)
    assert runtime.calls[-1] == ("dynamic", np.dtype(np.int32))
    gpu.local.array(4, gpu.uint8)
    assert runtime.calls[-1] == ("local", (4,), np.dtype(np.uint8))
    frozen = gpu.const.array_like(np.arange(3))
    with pytest.raises(ValueError):
        frozen[0] = 1
    assert dict(gpu.shared)["array"] is gpu.shared.array


@pytest.mark.parametrize("op, old, value, new", [
    ("add", 5, 3, 8), ("sub", 5, 3, 2), ("and_", 6, 3, 2), ("or_", 4, 1, 5), ("xor", 6, 3, 5),
    ("exch", 5, 9, 9), ("max", 5, 9, 9), ("max", 5, 1, 5), ("min", 5, 1, 1),
    ("inc", 3, 4, 4), ("inc", 4, 4, 0), ("dec", 0, 4, 4), ("dec", 7, 4, 4), ("dec", 3, 4, 2),
])
def test_atomic_semantics(runtime, op, old, value, new):
    ary = np.array([old], np.int64)
    assert getattr(gpu.atomic, op)(ary, 0, value) == old
    assert ary[0] == new


def test_nan_aware_atomics(runtime):
    ary = np.array([np.nan, 1.0, 1.0])
    gpu.atomic.nanmax(ary, 0, 2.0)
    gpu.atomic.nanmax(ary, 1, np.nan)
    gpu.atomic.nanmin(ary, 2, 0.5)
    assert list(ary) == [2.0, 1.0, 0.5]
    plain = np.array([np.nan])
    gpu.atomic.max(plain, 0, 2.0)
    assert math.isnan(plain[0])


def test_compare_and_swap(runtime):
    ary = np.array([0, 5])
    assert gpu.atomic.cas(ary, 0, 0, 7) == 0 and ary[0] == 7
    assert gpu.atomic.cas(ary, 1, 0, 7) == 5 and ary[1] == 5


def test_atomic_table_matches_namespace():
    names = {name for name, _ in gpu.atomic}
    assert names == set(ATOMIC_UPDATES) | {"cas"}
    assert gpu.atomic.add.__qualname__ == "atomic.add" and "atomic" in gpu.atomic.add.__doc__


def test_the_geometry_and_the_groups_of_primitives_realize_their_interfaces():
    assert realizes(RuntimeGeometry, GeometryStub) and realizes(PrimitiveGroup, Namespace)
    assert dict(PrimitiveGroup("group", array=len)) == {"array": len}


def test_a_group_gives_its_primitives_as_attributes():
    group = PrimitiveGroup("group", array=len)
    assert group.array is len
    with pytest.raises(AttributeError, match=r"unigpu\.group has no primitive 'other'"):
        group.other


def test_a_group_lists_its_primitives():
    assert "array" in dir(PrimitiveGroup("group", array=len))
