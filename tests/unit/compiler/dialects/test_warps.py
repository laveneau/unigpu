"""The warps of the target languages (unit: no collaborator)."""

import pytest

from unigpu.compiler.dialects.metal import MetalWarps
from unigpu.compiler.dialects.opencl import OpenCLWarps
from unigpu.compiler.dialects.warps import MissingWarps, WarpSyntax
from unigpu.errors import TranslationError

from ...mocks import realizes


@pytest.mark.parametrize("realization", [MetalWarps, OpenCLWarps, MissingWarps])
def test_they_are_warp_syntaxes(realization):
    assert realizes(realization, WarpSyntax)


def test_a_warp_of_metal_is_a_simdgroup():
    warps = MetalWarps()
    assert warps.barrier() == \
        "simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"
    assert (warps.size(), warps.lane()) == ("((int)_ug_warpsize)", "((int)_ug_laneid)")


def test_the_functions_of_metal_receive_their_position_in_the_warp():
    warps = MetalWarps()
    assert warps.kernel_parameters() == ["uint _ug_warpsize [[threads_per_simdgroup]]",
                                         "uint _ug_laneid [[thread_index_in_simdgroup]]"]
    assert warps.device_parameters() == ["uint _ug_warpsize", "uint _ug_laneid"]
    assert warps.device_arguments() == ["_ug_warpsize", "_ug_laneid"]


def test_metal_needs_nothing_else_for_its_warps():
    assert MetalWarps().header() == [] and MetalWarps().build_options() == ()


def test_a_warp_of_opencl_is_a_subgroup():
    warps = OpenCLWarps()
    assert warps.barrier() == "sub_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)"
    assert warps.size() == "((int)get_max_sub_group_size())"
    assert warps.lane() == "((int)get_sub_group_local_id())"
    assert warps.kernel_parameters() == warps.device_parameters() == []
    assert warps.device_arguments() == []


@pytest.mark.parametrize("extension, header", [
    (None, []), ("cl_khr_subgroups", ["#pragma OPENCL EXTENSION cl_khr_subgroups : enable"])])
def test_the_subgroups_of_opencl_enable_their_extension(extension, header):
    assert OpenCLWarps(extension).header() == header


@pytest.mark.parametrize("standard, options", [(None, ()), ("CL3.0", ("-cl-std=CL3.0",))])
def test_the_subgroups_of_opencl_choose_their_language_version(standard, options):
    assert OpenCLWarps(standard=standard).build_options() == options


@pytest.mark.parametrize("use", [MissingWarps.barrier, MissingWarps.size, MissingWarps.lane])
def test_a_device_without_warps_refuses_to_use_them(use):
    with pytest.raises(TranslationError) as error:
        use(MissingWarps("this device has no subgroups"))
    assert "cannot be used: this device has no subgroups" in str(error.value)
    assert "only if the whole block must synchronize" in str(error.value)
