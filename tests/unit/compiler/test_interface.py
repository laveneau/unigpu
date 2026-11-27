"""The binary interface between the generated code and the drivers, alone."""

from unigpu.compiler.interface import (CParameter, DriverSlot, KernelInterface, KernelParameter,
                                       ParameterLayout, ParamSlot, ProgramSource, SlotKind,
                                       TranslatedProgram)

from ..mocks import realizes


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
