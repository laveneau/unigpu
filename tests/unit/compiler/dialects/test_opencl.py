"""The OpenCL C dialect, with what it inherits from every dialect (unit: the kernel
parameters, the C names and literals, the text functions, the types, the slots and the layouts
are mocked)."""

import numpy as np
import pytest

from unigpu.compiler.dialects import DIALECTS, MetalDialect, OpenCLDialect, spelling
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.opencl import OpenCLAtomics, OpenCLWarps
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.interface import SlotKind
from unigpu.compiler.types import MemorySpace
from unigpu.errors import TranslationError
from unigpu.lang.runtime import Geometry

from ...mocks import mock_of, realizes
from ..value_doubles import BOOL, FLOAT32, FLOAT64, INT32, INT64, UINT16, array_type
from .dialect_doubles import parameter, patch_dialects


@pytest.fixture
def ocl(monkeypatch):
    patch_dialects(monkeypatch)
    return OpenCLDialect(FLOAT64)


def test_the_dialects_are_registered_by_target():
    assert DIALECTS == {"opencl": OpenCLDialect, "metal": MetalDialect}


def test_it_is_a_dialect_with_the_atomics_of_opencl():
    assert realizes(OpenCLDialect, Dialect)
    assert isinstance(OpenCLDialect.atomics, OpenCLAtomics)


def test_the_literals_are_those_of_c(ocl):
    assert ocl.literal(3, INT32) == "3:int32"
    spelling.c_literal.assert_called_once_with(3, INT32)


def test_ctypes_pointers_and_casts(ocl):
    assert ocl.ctype(UINT16) == "ushort" and ocl.storage_ctype(BOOL) == "uchar"
    assert ocl.pointer_type(array_type(FLOAT32)) == "__global float*"
    assert ocl.pointer_type(array_type(INT32, 1, MemorySpace.LOCAL)) == "int*"
    assert ocl.cast("(x + 1)", FLOAT32) == "((float)(x + 1))"


def test_a_device_without_double_precision_computes_in_float32(monkeypatch):
    patch_dialects(monkeypatch)
    assert OpenCLDialect(FLOAT64).default_float is FLOAT64
    no_double = OpenCLDialect(FLOAT64, supports_float64=False)
    assert no_double.default_float is FLOAT32 and not no_double.supports_float64
    with pytest.raises(TranslationError, match="the opencl backend does not support float64"):
        no_double.ctype(FLOAT64)


def test_the_header_enables_the_extensions_of_the_features(ocl):
    assert "cl_khr_fp64" in ocl.header(frozenset({"float64"}))
    assert "cl_khr_fp16" in ocl.header(frozenset({"float16"}))
    assert "pragma" not in ocl.header(frozenset())


def test_the_warps_are_those_of_the_language_unless_the_device_gives_its_own(ocl):
    assert isinstance(OpenCLDialect.warps, OpenCLWarps) and ocl.warps is OpenCLDialect.warps
    warps = mock_of(WarpSyntax)
    assert OpenCLDialect(FLOAT64, warps=warps).warps is warps


def test_the_header_of_a_program_that_uses_warps_is_completed_by_them(monkeypatch):
    patch_dialects(monkeypatch)
    warps = mock_of(WarpSyntax)
    warps.header.return_value = ["#pragma subgroups"]
    dialect = OpenCLDialect(FLOAT64, warps=warps)
    assert dialect.header(frozenset({"warps"})).endswith("\n#pragma subgroups\n")
    assert "#pragma subgroups" not in dialect.header(frozenset())


PARAMS = [
    parameter(SlotKind.BUFFER, "a", array_type(FLOAT32), 0),
    parameter(SlotKind.SHAPE, "a__shape0", INT32, 0, 0),
    parameter(SlotKind.SCALAR, "flag", BOOL, 1),
    parameter(SlotKind.SCALAR, "n", INT64, 2),
    parameter(SlotKind.DYNAMIC_SHARED, "_ug_dynamic_shared"),
    parameter(SlotKind.DYNAMIC_SHARED_SIZE, "_ug_dynamic_shared_bytes", INT32),
]


def test_the_kernel_interface_declares_the_parameters_in_order(ocl):
    interface = ocl.kernel_interface(PARAMS)
    assert interface.declarations == (
        "__global float* a", "int a__shape0", "int _ug_p_flag", "long n",
        "__local uchar* _ug_dynamic_shared", "int _ug_dynamic_shared_bytes")
    assert interface.prologue == ("bool flag = (_ug_p_flag != 0);",)
    assert [s.binding for s in interface.slots] == [0, 1, 2, 3, 4, 5]
    assert [s.arg_index for s in interface.slots[:4]] == [0, 0, 1, 2]


def test_the_slots_give_the_types_of_the_transferred_values(ocl):
    slots = ocl.kernel_interface(PARAMS).slots
    assert [s.dtype for s in slots] == [None, np.int32, np.int32, np.int64, None, np.int32]
    assert [s.kind for s in slots] == [p.kind for p in PARAMS]


def test_the_position_of_the_thread(ocl):
    assert ocl.geometry(Geometry.THREAD_IDX, 1) == "((int)get_local_id(1))"
    assert ocl.global_index(0) == "((int)get_global_id(0))"
    assert ocl.global_size(2) == "((int)get_global_size(2))"
    assert ocl.linear_thread_index() == \
        ("((((int)get_local_id(2)) * ((int)get_local_size(1)) + ((int)get_local_id(1))) * "
         "((int)get_local_size(0)) + ((int)get_local_id(0)))")
    assert ocl.block_size() == \
        "(((int)get_local_size(0)) * ((int)get_local_size(1)) * ((int)get_local_size(2)))"
    assert ocl.axis_name(2) == "z"
    assert ocl.geometry_parameters() == []
    assert ocl.device_geometry_parameters() == [] and ocl.device_geometry_arguments() == []


def test_the_memory_declarations(ocl):
    assert ocl.shared_declaration("float", "t", 16) == "__local float t[16];"
    assert ocl.local_declaration("int", "t", 4) == "int t[4];"
    assert ocl.constant_declaration("float", "w", ["1.0f", "2.0f"]) == \
        "__constant float w[2] = {1.0f, 2.0f};"
    assert ocl.constant_declaration("int", "e", []) == "__constant int e[1] = {0};"
    assert ocl.dynamic_shared_view("float") == "((__local float*)_ug_dynamic_shared)"


def test_the_synchronization(ocl):
    assert ocl.barrier() == "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)"
    assert ocl.sync_counter_declaration() == "__local int _ug_sync_counter;"
    assert "atomic_inc(counter);" in ocl.syncthreads_count_helper()
    assert ocl.syncthreads_count_call("p") == \
        f"_ug_syncthreads_count(&_ug_sync_counter, p, {ocl.linear_thread_index()})"


def test_signatures_printing_and_math(ocl):
    assert ocl.kernel_signature("k", ["int a", "int b"]) == "__kernel void k(int a,\n        int b)"
    assert ocl.device_signature("float", "f", ["float x", "int n"]) == "float f(float x, int n)"
    assert ocl.printf('"%d\\n"', ["i"]) == 'printf("%d\\n", i)'
    assert ocl.math_call("erf", ["x"]) == "erf(x)"
    assert ocl.supports_printf
