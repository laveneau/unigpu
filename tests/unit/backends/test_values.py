"""The value objects of the translated backends alone."""

from unigpu.backends.opencl import MeasuredKernel, OpenCLKernel
from unigpu.backends.translated import BoundArgument, SlotValue
from unigpu.backends.translation import BuiltProgram, CompiledProgram

from ..mocks import realizes


def test_each_value_realizes_its_interface():
    assert realizes(SlotValue, BoundArgument) and realizes(BuiltProgram, CompiledProgram)
    assert realizes(MeasuredKernel, OpenCLKernel)
