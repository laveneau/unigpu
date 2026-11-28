"""Atomic operations of OpenCL and of Metal (unit: the types, the targets and the C names are
mocked)."""

import pytest

from unigpu.compiler.dialects import atomics, metal, opencl
from unigpu.compiler.dialects.atomics import AtomicSyntax, AtomicTarget, ElementAddress
from unigpu.compiler.dialects.metal import MetalAtomics
from unigpu.compiler.dialects.opencl import OpenCLAtomics
from unigpu.compiler.types import MemorySpace

from ...mocks import mock_of, patched, realizes
from ..value_doubles import FLOAT32, INT32, UINT32, array_type, patched_types

C_NAMES = {"int32": "int", "uint32": "uint", "float32": "float"}
OPENCL = OpenCLAtomics({"add": "atomic_add"}, {MemorySpace.GLOBAL: "__global"})
METAL = MetalAtomics({"max": "atomic_fetch_max_explicit"},
                     {MemorySpace.GLOBAL: "device", MemorySpace.SHARED: "threadgroup"})


@pytest.fixture(autouse=True)
def names(monkeypatch):
    """The C names of the types and the types are mocked."""
    for module in (atomics, metal, opencl):
        patched(monkeypatch, module, "c_name", side_effect=lambda ty: C_NAMES[ty.name])
    for module in (atomics, metal):
        patched_types(monkeypatch, module)


def target(dtype, space=MemorySpace.GLOBAL):
    return mock_of(AtomicTarget, address="&a[0]", aty=array_type(dtype, 1, space))


def test_the_atomics_realize_their_interfaces():
    assert realizes(ElementAddress, AtomicTarget)
    assert realizes(OpenCLAtomics, AtomicSyntax) and realizes(MetalAtomics, AtomicSyntax)


def test_an_element_address_keeps_its_fields():
    aty = array_type(INT32)
    assert (ElementAddress("&a[0]", aty).address, ElementAddress("&a[0]", aty).aty) == \
        ("&a[0]", aty)


@pytest.mark.parametrize("op, dtype", [("add", FLOAT32), ("inc", UINT32)])
def test_an_operation_without_native_function_is_emulated(op, dtype):
    assert OPENCL.native(op, target(dtype), "1") is None


def test_the_native_functions_apply_to_32_bit_integers():
    assert OPENCL.native("add", target(INT32), "1") == "atomic_add(&a[0], 1)"
    assert METAL.native("max", target(UINT32, MemorySpace.SHARED), "v") == \
        "atomic_fetch_max_explicit((threadgroup atomic_uint*)&a[0], v, memory_order_relaxed)"
    assert METAL.native("max", target(INT32), "v") == \
        "atomic_fetch_max_explicit((device atomic_int*)&a[0], v, memory_order_relaxed)"


@pytest.mark.parametrize("atomics_of, expected", [
    (OPENCL, "desired = as_uint((float)(old + v));"),
    (METAL, "desired = as_type<uint>((float)(old + v));"),
])
def test_an_update_is_a_compare_and_swap_loop(atomics_of, expected):
    helper = atomics_of.update_helper("h", "old + v", array_type(FLOAT32))
    assert helper.startswith("float h(") and expected in helper


def test_the_compare_and_swap_helpers():
    assert "return as_int(atomic_cmpxchg((volatile __global uint*)p" in \
        OPENCL.cas_helper("c", array_type(INT32))
    helper = METAL.cas_helper("c", array_type(FLOAT32))
    assert helper.startswith("float c(device float* p,") and \
        "return as_type<float>(expected);" in helper
