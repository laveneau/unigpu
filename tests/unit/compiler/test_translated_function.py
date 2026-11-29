"""The code of a kernel and of a device function alone: parameters of the ABI and rendering
(unit: the dialect, the interfaces, the parameters, the types and the C names are mocked)."""

import pytest

from unigpu.compiler import translated
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.interface import KernelInterface, KernelParameter, SlotKind
from unigpu.compiler.translated import (DYNAMIC_SHARED_PARAMETERS, DeviceFunctionCode,
                                        KernelCode, TranslatedFunction, shape_name)

from ..mocks import mock_of, patched, realizes
from .value_doubles import FLOAT32, INT32, array_type, patched_types

ARRAY = array_type(FLOAT32, 2)


def parameter(kind, cname, ty=None, arg_index=-1, dim=0):
    return mock_of(KernelParameter, kind=kind, cname=cname, ty=ty, arg_index=arg_index, dim=dim)


def fields(param):
    return param.kind, param.cname, param.ty, param.arg_index, param.dim


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The types, the parameters and the C names are mocks; a C name is its Python name."""
    patched_types(monkeypatch, translated)
    patched(monkeypatch, translated, "c_identifier", side_effect=lambda name: name)
    return patched(monkeypatch, translated, "CParameter", side_effect=parameter)


def function(kind, return_type=None, **values):
    defaults = dict(cname="f", param_names=("a", "n"), param_types=(ARRAY, INT32),
                    return_type=return_type, body=["    a[0] = n;"], declarations=[],
                    local_variables=[], helpers=[])
    return kind(**{**defaults, **values})


def interface(declarations, prologue=()):
    return mock_of(KernelInterface, declarations=declarations, slots=(), prologue=prologue)


@pytest.fixture
def dialect():
    dialect = mock_of(Dialect, warps=mock_of(WarpSyntax))
    dialect.warps.kernel_parameters.return_value = ["uint lane [[lane]]"]
    dialect.warps.device_parameters.return_value = ["uint lane"]
    dialect.ctype.side_effect = lambda ty: {INT32: "int", FLOAT32: "float"}[ty]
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


def test_the_dimensions_of_an_array_have_their_own_c_names():
    assert shape_name("a", 1) == "a__shape1"


def test_an_array_is_passed_with_its_dimensions_then_the_scalars():
    assert [fields(p) for p in function(KernelCode).kernel_parameters()] == [
        (SlotKind.BUFFER, "a", ARRAY, 0, 0), (SlotKind.SHAPE, "a__shape0", INT32, 0, 0),
        (SlotKind.SHAPE, "a__shape1", INT32, 0, 1), (SlotKind.SCALAR, "n", INT32, 1, 0)]
    translated.c_identifier.assert_any_call("a")


def test_the_dynamic_shared_memory_comes_last_with_its_size():
    parameters = function(KernelCode, uses_dynamic_shared=True).kernel_parameters()
    assert parameters[-2:] == list(DYNAMIC_SHARED_PARAMETERS)


def test_a_kernel_starts_with_the_prologue_of_its_interface(dialect):
    kernel = function(KernelCode, uses_sync_counter=True, declarations=["local x;"],
                      local_variables=[("s", FLOAT32)])
    assert kernel.render(dialect, interface(("global float* a",), ("int i = 0;",))) \
        .split("\n") == ["kernel void f(global float* a) {", "    int i = 0;",
                         "    int _ug_sync = 0;", "    local x;", "    float s;", "    a[0] = n;",
                         "}"]


def test_a_kernel_without_interface_gets_that_of_the_dialect(collaborators, dialect):
    dialect.kernel_interface.return_value = interface(("int n",))
    assert function(KernelCode).render(dialect).startswith("kernel void f(int n) {")
    (parameters,), _ = dialect.kernel_interface.call_args
    assert [p.cname for p in parameters] == ["a", "a__shape0", "a__shape1", "n"]


def test_a_device_function_receives_the_dimensions_and_the_geometry(dialect):
    rendered = function(DeviceFunctionCode, return_type=INT32).render(dialect)
    assert rendered.split("\n")[0] == (
        "int f(global float* a, int a__shape0, int a__shape1, int n, uint3 _ug_tid) {")
    dialect.pointer_type.assert_called_once_with(ARRAY)


def test_a_kernel_that_uses_warps_receives_its_position_in_the_warp(dialect):
    kernel = function(KernelCode, uses_warps=True)
    assert kernel.render(dialect, interface(("int n",))).startswith(
        "kernel void f(int n, uint lane [[lane]]) {")


def test_a_device_function_that_uses_warps_receives_the_position_in_the_warp(dialect):
    rendered = function(DeviceFunctionCode, uses_warps=True).render(dialect)
    assert rendered.split("\n")[0].endswith("int n, uint3 _ug_tid, uint lane) {")


def test_a_device_function_without_return_value_is_void(dialect):
    assert function(DeviceFunctionCode).render(dialect).startswith("void f(")
