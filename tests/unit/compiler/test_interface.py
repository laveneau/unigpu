"""The binary interface between the generated code and the drivers, alone (unit: the types are
mocked)."""

import pytest

from unigpu.compiler.interface import (CParameter, DriverSlot, KernelInterface, KernelParameter,
                                       ParameterLayout, ParamSlot, ProgramSource, SlotKind,
                                       TranslatedProgram)

from ..mocks import realizes
from .value_doubles import FLOAT32, INT32, array_type


def test_each_description_realizes_its_interface():
    assert realizes(CParameter, KernelParameter) and realizes(DriverSlot, ParamSlot)
    assert realizes(ParameterLayout, KernelInterface)
    assert realizes(ProgramSource, TranslatedProgram)


def test_a_parameter_without_argument_nor_dimension():
    parameter = CParameter(SlotKind.DYNAMIC_SHARED, "_ug_dynamic_shared")
    assert (parameter.ty, parameter.arg_index, parameter.dim) == (None, -1, 0)


def test_a_slot_without_argument_nor_type():
    slot = DriverSlot(SlotKind.DYNAMIC_SHARED_SIZE, 3)
    assert (slot.arg_index, slot.dim, slot.dtype) == (-1, 0, None)


def test_a_program_reads_as_its_source():
    assert str(ProgramSource("kernel void k() {}", "k", (), ())) == "kernel void k() {}"


def test_a_program_needs_no_build_option_by_default():
    assert ProgramSource("", "k", (), ()).build_options == ()


def test_a_parameter_gives_its_scalar_or_array_type():
    array = array_type(FLOAT32)
    assert CParameter(SlotKind.SHAPE, "n", INT32).scalar_type == INT32
    assert CParameter(SlotKind.BUFFER, "a", array).array_type == array
    with pytest.raises(TypeError, match="a is not a scalar parameter"):
        CParameter(SlotKind.BUFFER, "a", array).scalar_type
    with pytest.raises(TypeError, match="n is not an array parameter"):
        CParameter(SlotKind.SHAPE, "n", INT32).array_type
