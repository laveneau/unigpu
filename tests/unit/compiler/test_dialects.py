import math

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.dialects import DIALECTS, MetalDialect, OpenCLDialect
from unigpu.compiler.dialects.atomics import AtomicSyntax, AtomicTarget, ElementAddress
from unigpu.compiler.dialects.metal import MetalAtomics
from unigpu.compiler.dialects.opencl import OpenCLAtomics
from unigpu.compiler.interface import CParameter, SlotKind
from unigpu.errors import TranslationError
from unigpu.lang.runtime import Geometry

from ..mocks import realizes

OCL, MTL = OpenCLDialect(T.FLOAT64), MetalDialect()


def test_registry():
    assert DIALECTS == {"opencl": OpenCLDialect, "metal": MetalDialect}


@pytest.mark.parametrize("value, ty, expected", [
    (True, T.BOOL, "true"), (0, T.BOOL, "false"),
    (1.5, T.FLOAT32, "1.5f"), (2.0, T.FLOAT64, "2.0"), (-0.5, T.FLOAT32, "(-0.5f)"),
    (1e-10, T.FLOAT64, "1e-10"), (math.inf, T.FLOAT32, "INFINITY"),
    (-math.inf, T.FLOAT32, "(-INFINITY)"), (math.nan, T.FLOAT64, "NAN"),
    (1.0, T.FLOAT16, "((half)1.0f)"),
    (3, T.INT32, "3"), (-3, T.INT32, "(-3)"), (3, T.INT64, "3L"), (3, T.UINT32, "3u"),
    (3, T.UINT64, "3ul"), (3, T.INT8, "((char)3)"), (3, T.UINT8, "((uchar)3u)"),
])
def test_literals(value, ty, expected):
    assert OCL.literal(value, ty) == expected


def test_ctypes_and_pointers():
    assert OCL.ctype(T.UINT16) == "ushort" and OCL.storage_ctype(T.BOOL) == "uchar"
    assert OCL.pointer_type(T.ContiguousArrayType(T.FLOAT32, 1)) == "__global float*"
    assert OCL.pointer_type(T.ContiguousArrayType(T.INT32, 1, T.MemorySpace.LOCAL)) == "int*"
    assert MTL.pointer_type(T.ContiguousArrayType(T.FLOAT32, 2, T.MemorySpace.SHARED)) == \
        "threadgroup float*"
    assert OCL.cast("x", T.FLOAT32) == "((float)(x))"


def test_float64_support():
    with pytest.raises(TranslationError, match="float64"):
        MTL.ctype(T.FLOAT64)
    assert MetalDialect(T.FLOAT64).default_float is T.FLOAT32
    no_double = OpenCLDialect(T.FLOAT64, supports_float64=False)
    assert no_double.default_float is T.FLOAT32 and not no_double.supports_float64


def test_headers():
    assert "cl_khr_fp64" in OCL.header(frozenset({"float64"}))
    assert "cl_khr_fp16" in OCL.header(frozenset({"float16"}))
    assert "pragma" not in OCL.header(frozenset())
    assert "#include <metal_stdlib>" in MTL.header(frozenset())


PARAMS = [
    CParameter(SlotKind.BUFFER, "a", T.ContiguousArrayType(T.FLOAT32, 1), 0),
    CParameter(SlotKind.SHAPE, "a__shape0", T.INT32, 0, 0),
    CParameter(SlotKind.SCALAR, "flag", T.BOOL, 1),
    CParameter(SlotKind.SCALAR, "n", T.INT64, 2),
    CParameter(SlotKind.DYNAMIC_SHARED, "_ug_dynamic_shared"),
    CParameter(SlotKind.DYNAMIC_SHARED_SIZE, "_ug_dynamic_shared_bytes", T.INT32),
]


def test_opencl_kernel_interface():
    interface = OCL.kernel_interface(PARAMS)
    assert interface.declarations == (
        "__global float* a", "int a__shape0", "int _ug_p_flag", "long n",
        "__local uchar* _ug_dynamic_shared", "int _ug_dynamic_shared_bytes")
    assert [s.binding for s in interface.slots] == [0, 1, 2, 3, 4, 5]
    assert interface.prologue == ("bool flag = (_ug_p_flag != 0);",)
    assert interface.slots[2].dtype == np.int32 and interface.slots[3].dtype == np.int64
    assert interface.slots[0].dtype is None


def test_metal_kernel_interface():
    interface = MTL.kernel_interface([p for p in PARAMS if p.cname != "n"])
    assert interface.declarations[0] == "device float* a [[buffer(0)]]"
    assert interface.declarations[1] == "constant int& a__shape0 [[buffer(1)]]"
    assert interface.declarations[2] == "constant int& _ug_p_flag [[buffer(2)]]"
    assert interface.declarations[3] == \
        "threadgroup uchar* _ug_dynamic_shared [[threadgroup(0)]]"
    assert interface.declarations[4] == \
        "constant int& _ug_dynamic_shared_bytes [[buffer(3)]]"
    assert interface.declarations[-1] == "uint3 _ug_gdim [[threadgroups_per_grid]]"
    assert [s.binding for s in interface.slots] == [0, 1, 2, 0, 3]
    assert interface.prologue == ("bool flag = (_ug_p_flag != 0);",)


def test_geometry_expressions():
    assert OCL.geometry(Geometry.THREAD_IDX, 1) == "((int)get_local_id(1))"
    assert OCL.global_index(0) == "((int)get_global_id(0))"
    assert OCL.global_size(2) == "((int)get_global_size(2))"
    assert MTL.geometry(Geometry.GRID_DIM, 2) == "((int)_ug_gdim.z)"
    assert MTL.global_index(0) == "(((int)_ug_bid.x) * ((int)_ug_bdim.x) + ((int)_ug_tid.x))"
    assert MTL.global_size(1) == "(((int)_ug_gdim.y) * ((int)_ug_bdim.y))"
    assert "get_local_id(2)" in OCL.linear_thread_index()
    assert OCL.block_size().count("get_local_size") == 3
    assert MTL.device_geometry_arguments() == ["_ug_tid", "_ug_bid", "_ug_bdim", "_ug_gdim"]
    assert MTL.device_geometry_parameters() == ["uint3 _ug_tid", "uint3 _ug_bid",
                                                "uint3 _ug_bdim", "uint3 _ug_gdim"]
    assert OCL.syncthreads_count_call("p").startswith("_ug_syncthreads_count(&")
    assert OCL.device_geometry_parameters() == [] and OCL.device_geometry_arguments() == []


def test_memory_declarations():
    assert OCL.shared_declaration("float", "t", 16) == "__local float t[16];"
    assert MTL.shared_declaration("float", "t", 16) == "threadgroup float t[16];"
    assert MTL.local_declaration("int", "t", 4) == "int t[4];"
    assert OCL.constant_declaration("float", "w", ["1.0f", "2.0f"]) == \
        "__constant float w[2] = {1.0f, 2.0f};"
    assert MTL.constant_declaration("int", "e", []) == "constant int e[1] = {0};"
    assert MTL.dynamic_shared_view("float") == "((threadgroup float*)_ug_dynamic_shared)"
    assert OCL.sync_counter_declaration() == "__local int _ug_sync_counter;"
    assert "atomic_int" in MTL.sync_counter_declaration()


def test_atomics():
    g = T.ContiguousArrayType(T.INT32, 1)
    u, f = (T.ContiguousArrayType(ty, 1) for ty in (T.UINT32, T.FLOAT32))
    shared_u = T.ContiguousArrayType(T.UINT32, 1, T.MemorySpace.SHARED)
    assert OCL.atomics.native("add", ElementAddress("&a[0]", g), "1") == "atomic_add(&a[0], 1)"
    assert OCL.atomics.native("add", ElementAddress("&a[0]", f), "1") is None
    assert OCL.atomics.native("inc", ElementAddress("&a[0]", u), "1") is None
    assert MTL.atomics.native("max", ElementAddress("&a[0]", shared_u), "v") == \
        "atomic_fetch_max_explicit((threadgroup atomic_uint*)&a[0], v, memory_order_relaxed)"
    assert "atomic_cmpxchg" in OCL.atomics.update_helper("h", "old + v", f)
    assert "as_type<float>" in MTL.atomics.update_helper("h", "old + v", f)
    assert "as_int(atomic_cmpxchg" in OCL.atomics.cas_helper("c", g)
    assert "atomic_compare_exchange_weak_explicit" in MTL.atomics.cas_helper("c", f)


def test_the_atomics_realize_their_interfaces():
    assert realizes(ElementAddress, AtomicTarget)
    assert realizes(OpenCLAtomics, AtomicSyntax) and realizes(MetalAtomics, AtomicSyntax)


def test_printf_and_math():
    assert OCL.printf('"%d\\n"', ["i"]) == 'printf("%d\\n", i)'
    with pytest.raises(TranslationError, match="print"):
        MTL.printf('""', [])
    assert MTL.math_call("hypot", ["a", "b"]) == "sqrt((a) * (a) + (b) * (b))"
    assert MTL.math_call("sqrt", ["x"]) == "sqrt(x)"
    assert OCL.math_call("erf", ["x"]) == "erf(x)"
    with pytest.raises(TranslationError, match="erf"):
        MTL.math_call("erf", ["x"])


def test_signatures():
    assert OCL.kernel_signature("k", ["int a", "int b"]) == "__kernel void k(int a,\n        int b)"
    assert MTL.kernel_signature("k", ["int a"]) == "kernel void k(int a)"
    assert OCL.device_signature("float", "f", ["float x"]) == "float f(float x)"
    assert "barrier(CLK_LOCAL_MEM_FENCE" in OCL.barrier()
    assert "threadgroup_barrier" in MTL.barrier()
    assert "_ug_syncthreads_count" in OCL.syncthreads_count_helper()
    assert "atomic_store_explicit" in MTL.syncthreads_count_helper()
