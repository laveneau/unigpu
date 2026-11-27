"""The value objects of the core alone: launches, options, devices, arguments, positions."""

from unigpu.core.arguments import LaunchArguments, PreparedArguments
from unigpu.core.device import DeviceInfo, DeviceSpecs
from unigpu.core.launch import LaunchConfig, LaunchParameters
from unigpu.core.options import JitOptions, JitSettings
from unigpu.errors import SourceLocation, SourcePosition

from ..mocks import realizes


def test_each_value_realizes_its_interface():
    assert realizes(LaunchParameters, LaunchConfig) and realizes(JitSettings, JitOptions)
    assert realizes(DeviceSpecs, DeviceInfo) and realizes(LaunchArguments, PreparedArguments)
    assert realizes(SourcePosition, SourceLocation)


def test_a_position_reads_as_file_line_and_function():
    assert str(SourcePosition("k.py", 3, "kernel")) == "k.py:3, in kernel()"
