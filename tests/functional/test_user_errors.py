"""Errors met by students: clear, located messages."""

import inspect

import numpy as np
import pytest

import unigpu as gpu

from . import kernels as K

f32 = np.zeros(8, np.float32)


@gpu.jit
def returns_value(a):
    return a[0]


@gpu.jit
def uses_slice(a):
    a[1:3] = 0


@gpu.jit
def calls_undecorated(a):
    a[0] = sorted(a)


@gpu.jit
def wrong_index_count(a):
    a[0] = 1


@gpu.jit
def dynamic_size_shared(a, n):
    t = gpu.shared.array(n, gpu.float32)
    t[0] = a[0]


@gpu.jit
def uses_list(a):
    t = [1, 2]
    a[0] = t[0]


@gpu.jit
def unknown_name(a):
    a[0] = undefined_name  # noqa: F821


@pytest.mark.parametrize("kernel, args, message", [
    (returns_value, (f32,), "does not return a value"),
    (uses_slice, (f32,), "slices"),
    (calls_undecorated, (f32,), "jit\\(device=True\\)"),
    (wrong_index_count, (np.zeros((2, 2), np.float32),), "2 index"),
    (dynamic_size_shared, (f32, 4), "constant"),
    (uses_list, (f32,), "List"),
    (unknown_name, (f32,), "unknown name"),
], ids=lambda value: getattr(value, "__name__", "") if callable(value) else "")
@pytest.mark.parametrize("target", ["opencl", "metal"])
def test_translation_errors_point_to_the_line(kernel, args, message, target):
    with pytest.raises(gpu.TranslationError, match=message) as error:
        gpu.translate(kernel, *args, target=target)
    assert "test_user_errors.py:" in str(error.value)


def test_error_location_is_exact():
    with pytest.raises(gpu.TranslationError) as error:
        gpu.translate(uses_slice, f32)
    line = inspect.getsourcelines(uses_slice.py_func)[1] + 2
    assert f"test_user_errors.py:{line}, in uses_slice()" in str(error.value)


def test_metal_rejects_float64():
    with pytest.raises(gpu.TranslationError, match="float64"):
        gpu.translate(K.vadd, np.zeros(4), np.zeros(4), np.zeros(4), target="metal")


def test_launch_configuration_errors(sim_device):
    with pytest.raises(gpu.LaunchError, match="configuration"):
        K.vadd(f32, f32, f32)
    with pytest.raises(gpu.LaunchError, match="syntax"):
        K.vadd[1](f32, f32, f32)
    with pytest.raises(gpu.LaunchError, match="strictly positive"):
        K.vadd[0, 32](f32, f32, f32)
    with pytest.raises(gpu.LaunchError, match="too large"):
        K.vadd[1, 2048](f32, f32, f32)
    with pytest.raises(gpu.LaunchError, match="shared memory"):
        K.vadd[1, 32, 0, 10 ** 9](f32, f32, f32)
    with pytest.raises(gpu.LaunchError, match="bytes"):
        K.vadd[1, 32, 0, -1](f32, f32, f32)


def test_primitives_outside_a_kernel():
    with pytest.raises(gpu.KernelContextError):
        gpu.grid(1)
    with pytest.raises(gpu.KernelContextError):
        _ = gpu.threadIdx.x


def test_simulator_detects_out_of_bounds_accesses(sim_device):
    @gpu.jit
    def no_bounds_check(a):
        a[gpu.grid(1)] = 1

    with pytest.raises(IndexError, match="out of bounds") as error:
        no_bounds_check[1, 16](gpu.device_array(10, np.float32))
    assert "threadIdx=(10, 0, 0)" in "".join(getattr(error.value, "__notes__", []))


def test_translate_needs_types():
    with pytest.raises(gpu.UnigpuError, match="signature"):
        gpu.translate(K.vadd)
    assert "__kernel void scale_declared" in gpu.translate(K.scale_declared)
    with pytest.raises(ValueError, match="unknown target"):
        gpu.translate(K.vadd, f32, f32, f32, target="vulkan")
