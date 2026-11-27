"""GPU primitives, math functions and built-in functions."""

import math

import numpy as np
import pytest

import unigpu as gpu
from unigpu.compiler import types as T
from unigpu.compiler.intrinsics import default_registry
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.errors import TranslationError

from .helpers import A, metal, opencl, program

TABLE = np.arange(6, dtype=np.int32).reshape(2, 3)


def k_geometry(out):
    x, y, z = gpu.grid(3)
    w, h = gpu.gridsize(2)
    out[0] = gpu.threadIdx.x + gpu.blockIdx.y + gpu.blockDim.z + gpu.gridDim.x
    out[1] = x + y + z + w + h + gpu.gridsize(1)


def test_geometry():
    src = opencl(k_geometry, A(T.INT32))
    assert "x = (int)get_global_id(0);" in src and "z = (int)get_global_id(2);" in src
    assert "w = (int)get_global_size(0);" in src
    assert "((int)get_local_id(0)) + ((int)get_group_id(1))" in src
    src = metal(k_geometry, A(T.INT32))
    assert "((int)_ug_tid.x) + ((int)_ug_bid.y)" in src


@pytest.mark.parametrize("body, message", [
    ("gpu.threadIdx.w", "x, y and z"),
    ("gpu.grid(4)", "1, 2 or 3"),
    ("gpu.grid(n)", "constant"),
    ("gpu.grid(1, 2)", "argument"),
    ("gpu.grid(ndim=1)", "keyword arguments"),
    ("gpu.syncthreads(1)", "argument"),
])
def test_geometry_errors(make_kernel, body, message):
    kernel = make_kernel(f"import unigpu as gpu\ndef k(a, n):\n    a[0] = {body}\n")
    with pytest.raises(TranslationError, match=message):
        opencl(kernel, A(T.INT32), T.INT32)


def k_sync(a, out):
    gpu.syncthreads()
    out[0] = gpu.syncthreads_count(int(a[0] > 0))
    out[1] = gpu.syncthreads_and(a[0])
    out[2] = gpu.syncthreads_or(np.uint8(1))


def test_synchronization():
    src = opencl(k_sync, A(T.INT32), A(T.INT32))
    assert "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);" in src
    assert "__local int _ug_sync_counter;" in src
    assert src.count("int _ug_syncthreads_count(") == 1
    assert "== (((int)get_local_size(0))" in src and "> 0)" in src


@pytest.mark.parametrize("predicate", ["a[0] > 0", "a[0]", "True"])
def test_vote_predicates_must_be_integers_like_in_numba(make_kernel, predicate):
    kernel = make_kernel(f"import unigpu as gpu\ndef k(a, n):\n"
                         f"    n = gpu.syncthreads_count({predicate})\n")
    with pytest.raises(TranslationError, match=r"int\(condition\)"):
        opencl(kernel, A(T.FLOAT32), T.INT32)


@gpu.jit(device=True)
def device_sync(x):
    return gpu.syncthreads_count(x)


def k_sync_in_device(out):
    out[0] = device_sync(1)


def test_syncthreads_count_only_in_kernels():
    with pytest.raises(TranslationError, match="kernel itself"):
        opencl(k_sync_in_device, A(T.INT32))


def k_memory(a):
    tile = gpu.shared.array(shape=(4, 8), dtype=gpu.float32)
    flags = gpu.shared.array(16, np.bool_)
    tmp = gpu.local.array(3, np.int64)
    dyn = gpu.shared.array(0, gpu.float32)
    dyn2 = gpu.shared.array(0, gpu.int32)
    table = gpu.const.array_like(TABLE)
    alias = tile
    alias[1, 2] = tmp[0] + table[1, 2] + dyn[0] + dyn2[0] + flags[3]
    a[0] = tile.size + tile.shape[1] + tile.ndim + dyn.size + len(table)


def test_memory_spaces():
    prog = program(k_memory, A())
    src = prog.source
    assert "__local float tile[32];  // shared.array((4, 8))" in src
    assert "__local uchar flags[16];" in src and "long tmp[3];  // local.array(3)" in src
    assert "__constant int _ug_const_table[6] = {0, 1, 2, 3, 4, 5};" in src
    assert "tile[1 * 8 + 2] = " in src and "_ug_const_table[1 * 3 + 2]" in src
    assert "((__local float*)_ug_dynamic_shared)[0]" in src
    assert "((__local int*)_ug_dynamic_shared)[0]" in src
    assert "a[0] = (float)((42 + (_ug_dynamic_shared_bytes / 4)) + 2);" in src  # folded
    kinds = [slot.kind.value for slot in prog.slots]
    assert kinds[-2:] == ["dynamic_shared", "dynamic_shared_size"]


@pytest.mark.parametrize("body, message", [
    ("t = gpu.shared.array(n, gpu.float32)", "constant"),
    ("t = gpu.shared.array((2, -1), gpu.float32)", "positive"),
    ("t = gpu.shared.array(4, 'nope')", "element type"),
    ("t = gpu.shared.array(4)", "a shape and a type"),
    ("t = gpu.shared.array(4, gpu.float32, order='C')", "unknown"),
    ("t = gpu.const.array_like(a)", "global"),
    ("t = gpu.const.array_like(TABLE)\n    t[0, 0] = 1", "cannot be modified"),
    ("t = gpu.local.array(4, gpu.float32)\n    t[0:2] = 1", "slices"),
])
def test_memory_errors(make_kernel, body, message):
    source = ("import numpy as np\nimport unigpu as gpu\nTABLE = np.zeros((2, 2))\n"
              f"def k(a, n):\n    {body}\n")
    with pytest.raises(TranslationError, match=message):
        opencl(make_kernel(source), A(), T.INT32)


@gpu.jit(device=True)
def device_shared():
    return gpu.shared.array(4, gpu.float32)


def k_shared_in_device(a):
    t = device_shared()
    a[0] = t


def test_shared_memory_only_in_kernels():
    with pytest.raises(TranslationError, match="kernel itself"):
        opencl(k_shared_in_device, A())


def k_atomics(a, f, s):
    shared = gpu.shared.array(4, gpu.uint32)
    gpu.atomic.add(a, 0, 1)
    gpu.atomic.inc(shared, 1, 9)
    gpu.atomic.nanmax(a, 1, 3)
    gpu.atomic.max(f, (0,), 2.5)
    gpu.atomic.exch(f, 1, 1.0)
    s[0] = gpu.atomic.cas(a, 2, 0, 1) + gpu.atomic.cas(f, 0, 1.0, 2.0)


def test_atomics_native_and_emulated():
    src = opencl(k_atomics, A(T.INT32), A(T.FLOAT32), A())
    assert "atomic_add(&a[0], 1);" in src
    assert "atomic_max(&a[1], 3);" in src            # integer nanmax → native max
    assert "_ug_atomic_inc_uint32_shared(&shared[1], 9u)" in src
    assert "_ug_atomic_max_float32_global(&f[0], 2.5f)" in src
    assert "_ug_atomic_exch_float32_global(&f[1], 1.0f)" in src
    assert "_ug_atomic_cas_int32_global(&a[2], 0, 1)" in src
    assert "_ug_atomic_cas_float32_global(&f[0], 1.0f, 2.0f)" in src


@pytest.mark.parametrize("body, dtype, message", [
    ("gpu.atomic.add(n, 0, 1)", T.INT32, "array"),
    ("gpu.atomic.add(a, 0)", T.INT32, "3"),
    ("gpu.atomic.add(a, 0, 1)", T.INT64, "int64"),
    ("gpu.atomic.and_(a, 0, 1)", T.FLOAT32, "integers"),
    ("t = gpu.local.array(2, gpu.int32)\n    gpu.atomic.add(t, 0, 1)", T.INT32, "global"),
    ("gpu.atomic.add(a, (0, 1), 1)", T.INT32, "index"),
])
def test_atomic_errors(make_kernel, body, dtype, message):
    source = f"import unigpu as gpu\ndef k(a, n):\n    {body}\n"
    with pytest.raises(TranslationError, match=message):
        opencl(make_kernel(source), A(dtype), T.INT32)


def k_math(x, i, out):
    out[0] = math.sqrt(i) + np.exp(x[0]) + math.atan2(x[0], 1)
    out[1] = math.floor(x[0]) + math.ceil(i) + math.trunc(x[0])
    out[2] = math.isnan(x[0]) + math.isinf(i) + np.isfinite(i)
    out[3] = min(x[0], 1, i) + max(i, 2) + min(True, i)
    out[4] = abs(x[0]) + abs(i) + abs(np.uint32(3)) + np.abs(True)
    out[5] = float(i) + int(x[0]) + bool(x[0]) + np.float32(i) + gpu.int8(2.7) + bool(out[0] > 0)
    out[6] = math.pi + math.hypot(x[0], 2.0) + math.erf(x[0])


def test_math_and_builtins():
    src = opencl(k_math, A(), T.INT64, A(T.FLOAT64))
    assert "sqrt(((double)(i)))" in src and "exp(x[0])" in src and "atan2(x[0], 1.0f)" in src
    assert "(long)(floor(x[0]))" in src and "ceil" not in src.split("out[1]")[1].split(";")[0]
    assert "((int)((bool)isnan(x[0]))) + 0) + 1" in src  # isinf/isfinite of an integer: constants
    assert "fmin(fmin(x[0], 1.0f), ((float)(i)))" in src and "max(i, 2L)" in src
    assert "min(1L, i)" in src
    assert "fabs(x[0])" in src and "(long)(abs(i))" in src and "(int)(abs(true))" in src
    assert "(x[0] != 0)" in src and "+ 2.0)" in src and "3.141592653589793f" in src
    assert "hypot(x[0], 2.0f)" in src and "erf(x[0])" in src


@pytest.mark.parametrize("body, message", [
    ("math.sqrt(1, 2)", "1 argument"),
    ("min(1)", "at least two"),
    ("len(n)", "array"),
    ("range(3)", "loop"),
    ("int(a)", "scalar"),
    ("sorted(a)", "not supported"),
    ("print(a)", "scalars"),
    ("print(1, file=2)", "sep"),
])
def test_builtin_errors(make_kernel, body, message):
    source = f"import math\ndef k(a, n):\n    x = {body}\n"
    with pytest.raises(TranslationError, match=message):
        opencl(make_kernel(source), A(), T.INT32)


def k_print(a, n):
    print("a =", a[0], "n =", n, n > 0, np.uint32(1), np.int64(2), np.float16(1), "%", sep="",
          end="!\n")


def test_print_formats():
    src = opencl(k_print, A(), T.INT32)
    assert 'printf("a =%fn =%d%d%u%ld%f%%!\\n", a[0], (int)(n), (int)(n > 0), (uint)(1u), 2L,' \
        in src


def test_registry_is_extensible():
    registry = IntrinsicRegistry()
    marker, other = object(), object()

    class Handler:
        pass

    registry.register(marker, Handler())
    assert isinstance(registry.call(marker), Handler) and registry.call(other) is None
    assert registry.attribute(marker) is None
    assert default_registry() is default_registry()
    assert default_registry().call(math.sqrt) is not None


def k_more_builtins(a, out):
    out[0] = min(True, False) + len(a.shape) + (True if a[0] > 0 else False)


def test_more_builtins():
    src = opencl(k_more_builtins, A(), A(T.INT64))
    assert "(((long)(min(1, 0))) + 1L)" in src  # booleans → int; len(a.shape) == 1
    assert "((long)((a[0] > 0.0f) ? true : false))" in src


def k_print_metal(a):
    print(a[0])


def test_print_is_refused_on_metal():
    with pytest.raises(TranslationError, match="print"):
        metal(k_print_metal, A())
