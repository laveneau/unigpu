"""Translation of the warps: what each function receives, and the devices without warps."""

import inspect

import pytest

import unigpu as gpu
from unigpu import lang
from unigpu.compiler import MetalDialect, OpenCLDialect, translate
from unigpu.compiler import types as T
from unigpu.compiler.dialects.opencl import OpenCLWarps
from unigpu.compiler.dialects.warps import MissingWarps
from unigpu.errors import TranslationError
from unigpu.lang import laneid

VECTOR = T.ContiguousArrayType(T.INT32, 1)


@gpu.jit(device=True)
def lane_plus(n):
    return laneid + n


@gpu.jit(device=True)
def through(n):
    return lane_plus(n)


@gpu.jit(device=True)
def twice(n):
    return 2 * n


def in_the_kernel(a):
    a[lang.threadIdx.x] = twice(lang.warpsize)
    lang.syncwarp()


def in_a_device_function(a):
    a[lang.threadIdx.x] = through(1) + twice(1)


def plain(a):
    a[lang.threadIdx.x] = twice(1)


def only_the_barrier(a):
    lang.syncwarp()


def only_the_lane(a):
    a[0] = laneid


def only_the_size(a):
    a[0] = lang.warpsize


def test_a_metal_kernel_receives_its_position_in_the_warp():
    source = translate(in_the_kernel, [VECTOR], MetalDialect()).source
    assert "uint _ug_laneid [[thread_index_in_simdgroup]]" in source
    assert "twice(((int)_ug_warpsize), _ug_tid, _ug_bid, _ug_bdim, _ug_gdim)" in source
    assert "simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);" in source


def test_the_position_in_the_warp_goes_through_the_device_functions_that_need_it():
    source = translate(in_a_device_function, [VECTOR], MetalDialect()).source
    assert source.count("_ug_gdim, _ug_warpsize, _ug_laneid)") == 2  # calls of both
    assert source.count("uint3 _ug_gdim, uint _ug_warpsize, uint _ug_laneid)") == 2
    assert "twice(1, _ug_tid, _ug_bid, _ug_bdim, _ug_gdim)" in source


@pytest.mark.parametrize("dialect", [MetalDialect(), OpenCLDialect()])
def test_a_kernel_without_warps_does_not_change(dialect):
    program = translate(plain, [VECTOR], dialect)
    assert program.build_options == ()
    assert not any(word in program.source for word in ("warp", "lane", "sub_group", "simd"))


def test_an_opencl_program_that_uses_warps_enables_the_subgroups_of_its_device():
    dialect = OpenCLDialect(warps=OpenCLWarps("cl_khr_subgroups", "CL2.0"))
    program = translate(in_a_device_function, [VECTOR], dialect)
    assert program.build_options == ("-cl-std=CL2.0",)
    assert "#pragma OPENCL EXTENSION cl_khr_subgroups : enable" in program.source
    assert "((int)get_sub_group_local_id()) + n" in program.source


@pytest.mark.parametrize("kernel, user", [
    (only_the_barrier, only_the_barrier), (only_the_lane, only_the_lane),
    (only_the_size, only_the_size), (in_a_device_function, lane_plus.py_func)])
def test_a_device_without_warps_shows_where_they_are_used(kernel, user):
    dialect = OpenCLDialect(warps=MissingWarps("this OpenCL device has no subgroups"))
    with pytest.raises(TranslationError) as error:
        translate(kernel, [VECTOR], dialect)
    message = str(error.value)
    assert "this OpenCL device has no subgroups" in message
    assert "only if the whole block must synchronize" in message
    lines, first = inspect.getsourcelines(user)
    assert error.value.location.line == first + len(lines) - 1  # its last line
    assert f"in {user.__name__}()" in message
