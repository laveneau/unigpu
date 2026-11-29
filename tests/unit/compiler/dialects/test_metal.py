"""The Metal Shading Language dialect (unit: the kernel parameters, the C names and literals,
the text functions, the types, the slots and the layouts are mocked)."""

import pytest

from unigpu.compiler.dialects import MetalDialect
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.metal import MetalAtomics, MetalWarps
from unigpu.compiler.interface import SlotKind
from unigpu.compiler.types import MemorySpace
from unigpu.errors import TranslationError
from unigpu.lang.runtime import Geometry

from ...mocks import realizes
from ..value_doubles import BOOL, FLOAT32, FLOAT64, INT32, INT64, array_type
from .dialect_doubles import parameter, patch_dialects


@pytest.fixture
def mtl(monkeypatch):
    patch_dialects(monkeypatch)
    return MetalDialect(FLOAT32)


def test_it_is_a_dialect_with_the_atomics_and_the_warps_of_metal():
    assert realizes(MetalDialect, Dialect)
    assert isinstance(MetalDialect.atomics, MetalAtomics)
    assert isinstance(MetalDialect.warps, MetalWarps)


def test_metal_has_no_double_precision(mtl):
    assert MetalDialect(FLOAT64).default_float is FLOAT32
    with pytest.raises(TranslationError, match="the metal backend does not support float64"):
        mtl.ctype(FLOAT64)


def test_the_header_includes_the_standard_library(mtl):
    assert "#include <metal_stdlib>\nusing namespace metal;" in mtl.header(frozenset())


def test_the_pointers_are_qualified_by_their_memory_space(mtl):
    assert mtl.pointer_type(array_type(FLOAT32, 2, MemorySpace.SHARED)) == "threadgroup float*"


def test_the_kernel_interface_binds_buffers_and_threadgroups_apart(mtl):
    interface = mtl.kernel_interface([
        parameter(SlotKind.BUFFER, "a", array_type(FLOAT32), 0),
        parameter(SlotKind.SHAPE, "a__shape0", INT32, 0, 0),
        parameter(SlotKind.SCALAR, "flag", BOOL, 1),
        parameter(SlotKind.SCALAR, "n", INT64, 2),
        parameter(SlotKind.DYNAMIC_SHARED, "_ug_dynamic_shared"),
        parameter(SlotKind.DYNAMIC_SHARED_SIZE, "_ug_dynamic_shared_bytes", INT32),
    ])
    assert interface.declarations[:6] == (
        "device float* a [[buffer(0)]]", "constant int& a__shape0 [[buffer(1)]]",
        "constant int& _ug_p_flag [[buffer(2)]]", "constant long& _ug_p_n [[buffer(3)]]",
        "threadgroup uchar* _ug_dynamic_shared [[threadgroup(0)]]",
        "constant int& _ug_dynamic_shared_bytes [[buffer(4)]]")
    assert interface.declarations[6:] == (
        "uint3 _ug_tid [[thread_position_in_threadgroup]]",
        "uint3 _ug_bid [[threadgroup_position_in_grid]]",
        "uint3 _ug_bdim [[threads_per_threadgroup]]", "uint3 _ug_gdim [[threadgroups_per_grid]]")
    assert [s.binding for s in interface.slots] == [0, 1, 2, 3, 0, 4]
    assert interface.prologue == ("bool flag = (_ug_p_flag != 0);", "long n = _ug_p_n;")


def test_the_position_of_the_thread(mtl):
    assert mtl.geometry(Geometry.GRID_DIM, 2) == "((int)_ug_gdim.z)"
    assert mtl.global_index(0) == "(((int)_ug_bid.x) * ((int)_ug_bdim.x) + ((int)_ug_tid.x))"
    assert mtl.global_size(1) == "(((int)_ug_gdim.y) * ((int)_ug_bdim.y))"
    assert mtl.device_geometry_arguments() == ["_ug_tid", "_ug_bid", "_ug_bdim", "_ug_gdim"]
    assert mtl.device_geometry_parameters() == ["uint3 _ug_tid", "uint3 _ug_bid",
                                                "uint3 _ug_bdim", "uint3 _ug_gdim"]


def test_the_memory_declarations(mtl):
    assert mtl.shared_declaration("float", "t", 16) == "threadgroup float t[16];"
    assert mtl.constant_declaration("int", "e", []) == "constant int e[1] = {0};"
    assert mtl.dynamic_shared_view("float") == "((threadgroup float*)_ug_dynamic_shared)"


def test_the_synchronization(mtl):
    assert mtl.barrier() == \
        "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"
    assert mtl.sync_counter_declaration() == "threadgroup atomic_int _ug_sync_counter;"
    assert "atomic_store_explicit(counter, 0, memory_order_relaxed);" in \
        mtl.syncthreads_count_helper()


def test_metal_kernels_do_not_print(mtl):
    assert not mtl.supports_printf
    with pytest.raises(TranslationError, match="print\\(\\) does not exist in Metal kernels"):
        mtl.printf('""', [])


@pytest.mark.parametrize("name, args, call", [
    ("hypot", ["a", "b"], "sqrt((a) * (a) + (b) * (b))"),
    ("log1p", ["a"], "log(1.0f + (a))"),
    ("expm1", ["a"], "(exp(a) - 1.0f)"),
    ("sqrt", ["x"], "sqrt(x)"),
])
def test_the_missing_math_functions_are_emulated(mtl, name, args, call):
    assert mtl.math_call(name, args) == call


def test_some_math_functions_do_not_exist(mtl):
    with pytest.raises(TranslationError, match="erf\\(\\) does not exist in Metal"):
        mtl.math_call("erf", ["x"])


def test_the_kernel_signature(mtl):
    assert mtl.kernel_signature("k", ["int a"]) == "kernel void k(int a)"
