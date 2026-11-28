"""The code of a kernel and of a device function alone: parameters of the ABI and rendering
(unit: dialect mocked)."""

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.names import DYNAMIC_SHARED, DYNAMIC_SHARED_BYTES
from unigpu.compiler.translated import DeviceFunctionCode, KernelCode, TranslatedFunction
from unigpu.compiler.interface import CParameter, ParameterLayout, SlotKind

from ..mocks import mock_of, realizes

ARRAY = T.ContiguousArrayType(T.FLOAT32, 2, T.MemorySpace.GLOBAL)


def function(kind, return_type=None, **fields):
    values = dict(cname="f", param_names=("a", "n"), param_types=(ARRAY, T.INT32),
                  return_type=return_type, body=["    a[0] = n;"], declarations=[],
                  local_variables=[], helpers=[])
    return kind(**{**values, **fields})


@pytest.fixture
def dialect():
    dialect = mock_of(Dialect)
    dialect.ctype.side_effect = lambda ty: {T.INT32: "int", T.FLOAT32: "float"}[ty]
    dialect.pointer_type.return_value = "global float*"
    dialect.device_geometry_parameters.return_value = ["uint3 _ug_tid"]
    dialect.device_signature.side_effect = lambda ty, name, declarations: (
        f"{ty} {name}({', '.join(declarations)})")
    dialect.kernel_signature.side_effect = lambda name, declarations: (
        f"kernel void {name}({', '.join(declarations)})")
    dialect.sync_counter_declaration.return_value = "int _ug_sync = 0;"
    return dialect


def test_both_codes_realize_a_translated_function():
    assert realizes(KernelCode, TranslatedFunction)
    assert realizes(DeviceFunctionCode, TranslatedFunction)


def test_an_array_is_passed_with_its_dimensions_then_the_scalars():
    assert function(KernelCode).kernel_parameters() == [
        CParameter(SlotKind.BUFFER, "a", ARRAY, 0),
        CParameter(SlotKind.SHAPE, "a__shape0", T.INT32, 0, 0),
        CParameter(SlotKind.SHAPE, "a__shape1", T.INT32, 0, 1),
        CParameter(SlotKind.SCALAR, "n", T.INT32, 1)]


def test_the_dynamic_shared_memory_comes_last_with_its_size():
    parameters = function(KernelCode, uses_dynamic_shared=True).kernel_parameters()
    assert parameters[-2:] == [
        CParameter(SlotKind.DYNAMIC_SHARED, DYNAMIC_SHARED),
        CParameter(SlotKind.DYNAMIC_SHARED_SIZE, DYNAMIC_SHARED_BYTES, T.INT32)]


def test_a_kernel_starts_with_the_prologue_of_its_interface(dialect):
    interface = ParameterLayout(("global float* a",), (), ("int i = 0;",))
    kernel = function(KernelCode, uses_sync_counter=True, declarations=["local x;"],
                      local_variables=[("s", T.FLOAT32)])
    assert kernel.render(dialect, interface).split("\n") == [
        "kernel void f(global float* a) {", "    int i = 0;", "    int _ug_sync = 0;",
        "    local x;", "    float s;", "    a[0] = n;", "}"]


def test_a_kernel_without_interface_gets_that_of_the_dialect(dialect):
    dialect.kernel_interface.return_value = ParameterLayout(("int n",), (), ())
    kernel = function(KernelCode)
    assert kernel.render(dialect).startswith("kernel void f(int n) {")
    dialect.kernel_interface.assert_called_once_with(kernel.kernel_parameters())


def test_a_device_function_receives_the_dimensions_and_the_geometry(dialect):
    rendered = function(DeviceFunctionCode, return_type=T.INT32).render(dialect)
    assert rendered.split("\n")[0] == (
        "int f(global float* a, int a__shape0, int a__shape1, int n, uint3 _ug_tid) {")


def test_a_device_function_without_return_value_is_void(dialect):
    assert function(DeviceFunctionCode).render(dialect).startswith("void f(")
