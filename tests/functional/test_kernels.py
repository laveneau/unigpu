"""Functional tests: each kernel is run on each detected device."""

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.numba_backend import is_cuda_simulator
from unigpu.compiler.dialects.warps import MissingWarps

from . import kernels as K

pytestmark = pytest.mark.filterwarnings("ignore::unigpu.UnigpuPerformanceWarning")

rng = np.random.default_rng(1234)


def is_simulated(device) -> bool:
    """Simulators (slow): the problem sizes are reduced."""
    return device.backend == "sim" or "simulator" in device.info.driver_version or \
        device.platform.version == "simulator"


def test_vector_addition(device):
    n = 1000
    a, b = rng.random(n, np.float32), rng.random(n, np.float32)
    d_c = gpu.device_array(n, np.float32)
    K.vadd[(n + 255) // 256, 256](gpu.to_device(a), gpu.to_device(b), d_c)
    np.testing.assert_allclose(d_c.copy_to_host(), a + b, rtol=1e-6)


def test_host_arrays_are_copied_back(device):
    a = np.arange(10, dtype=np.float32)
    c = np.zeros_like(a)
    with pytest.warns(gpu.UnigpuPerformanceWarning):
        K.vadd[1, 32](a, a, c)
    np.testing.assert_allclose(c, 2 * a)


def test_grid_stride_loop(device):
    n = 3000
    x, y = rng.random(n, np.float32), rng.random(n, np.float32)
    d_y = gpu.to_device(y)
    K.saxpy[4, 64](np.float32(2.5), gpu.to_device(x), d_y)
    np.testing.assert_allclose(d_y.copy_to_host(), 2.5 * x + y, rtol=1e-5)


def test_thread_geometry(device):
    out = gpu.device_array((100, 4), np.int32)
    K.geometry[4, 32](out)
    result, i = out.copy_to_host(), np.arange(100)
    np.testing.assert_array_equal(result[:, 0], i % 32)
    np.testing.assert_array_equal(result[:, 1], i // 32)
    assert (result[:, 2] == 32).all() and (result[:, 3] == 4).all()


def test_two_and_three_dimensional_grids(device):
    a = rng.random((37, 21), np.float32)
    d_b = gpu.device_array_like(a)
    K.scale2d[(3, 5), (8, 8)](gpu.to_device(a), d_b)
    np.testing.assert_allclose(d_b.copy_to_host(), a * 2 + np.arange(37)[:, None])
    d_out = gpu.device_array((3, 5, 7), np.int64)
    K.fill3d[(2, 2, 2), (4, 4, 2)](d_out)
    z, y, x = np.indices((3, 5, 7))
    np.testing.assert_array_equal(d_out.copy_to_host(), z * 100 + y * 10 + x)


def test_shared_memory_reduction(device):
    n = 1000
    a = rng.random(n, np.float32)
    blocks = (n + K.BLOCK - 1) // K.BLOCK
    partial = gpu.device_array(blocks, np.float32)
    K.block_sum[blocks, K.BLOCK](gpu.to_device(a), partial)
    assert partial.copy_to_host().sum() == pytest.approx(a.sum(), rel=1e-4)


def test_tiled_matrix_multiplication(device):
    n, m, p = (20, 19, 18) if is_simulated(device) else (70, 53, 41)
    A, B = rng.random((n, m), np.float32), rng.random((m, p), np.float32)
    C = gpu.device_array((n, p), np.float32)
    grid = ((p + K.TPB - 1) // K.TPB, (n + K.TPB - 1) // K.TPB)
    K.matmul_tiled[grid, (K.TPB, K.TPB)](gpu.to_device(A), gpu.to_device(B), C)
    np.testing.assert_allclose(C.copy_to_host(), A @ B, rtol=1e-4)


def test_global_and_shared_histograms(device):
    data = rng.integers(0, 10, 2000).astype(np.int32)
    hist = gpu.to_device(np.zeros(10, np.int32))
    K.histogram[16, 128](gpu.to_device(data), hist)
    np.testing.assert_array_equal(hist.copy_to_host(), np.bincount(data, minlength=10))
    shared_hist = gpu.to_device(np.zeros(K.NBINS, np.int32))
    K.shared_histogram[16, 128](gpu.to_device(data), shared_hist)
    np.testing.assert_array_equal(shared_hist.copy_to_host(),
                                  np.bincount(data % K.NBINS, minlength=K.NBINS))


def test_integer_atomics(device):
    values = rng.integers(1, 1000, 300).astype(np.int32)
    initial = np.array([0, 0, -1, 10 ** 6, -1, 0, 0, 0], np.int32)
    out = gpu.to_device(initial)
    K.integer_atomics[3, 128](gpu.to_device(values), out)
    expected = [values.sum(), -values.sum(), values.max(), values.min(),
                np.bitwise_and.reduce(values), np.bitwise_or.reduce(values),
                np.bitwise_xor.reduce(values), values.size]
    np.testing.assert_array_equal(out.copy_to_host(), expected)


def test_wrapping_increment_and_decrement(device):
    counters = gpu.to_device(np.zeros(2, np.uint32))
    K.wrapping_atomics[1, 32](23, counters)
    np.testing.assert_array_equal(counters.copy_to_host(), [23 % 5, (-23) % 5])


def test_float_atomics(device):
    values = rng.random(500, np.float32) + 0.5
    values[7] = np.nan
    initial = np.array([0, 0, -1, 10, -1, 10], np.float32)
    out = gpu.to_device(initial)
    K.float_atomics[4, 128](gpu.to_device(values), out)
    result = out.copy_to_host()
    finite = values[~np.isnan(values)]
    assert np.isnan(result[0]) and np.isnan(result[1])
    assert result[4] == finite.max() and result[5] == finite.min()


def test_compare_and_swap_elects_one_thread(device):
    winner = gpu.to_device(np.zeros(2, np.int32))
    olds = gpu.device_array(64, np.int32)
    K.compare_and_swap[2, 32](winner, olds)
    final, seen = winner.copy_to_host(), olds.copy_to_host()
    assert 1 <= final[0] <= 64 and final[1] == 7
    assert (seen == 0).sum() == 1 and set(seen[seen != 0]) == {final[0]}


def test_device_functions(device):
    v = (rng.random((50, 3)) * 1.5).astype(np.float32)
    out = gpu.device_array(50, np.float32)
    K.clamped_norms[2, 32](gpu.to_device(v), out)
    expected = np.clip(np.linalg.norm(v, axis=1), 0.5, 2.0)
    np.testing.assert_allclose(out.copy_to_host(), expected, rtol=1e-5)
    assert K.clamp(5, 0, 3) == 3  # a device function can also be called from Python


def test_device_function_receiving_shared_memory(device):
    a = np.arange(4 * K.BLOCK, dtype=np.float32)
    out = gpu.device_array_like(a)
    K.reverse_blocks[4, K.BLOCK](gpu.to_device(a), out)
    expected = a.reshape(4, K.BLOCK)[:, ::-1].ravel()
    np.testing.assert_array_equal(out.copy_to_host(), expected)


def test_local_memory(device):
    out = gpu.device_array(40, np.int32)
    K.local_digits[2, 32](out)
    i = np.arange(40)
    expected = sum(((i * (k + 1)) % 10) * 10 ** k for k in range(4))
    np.testing.assert_array_equal(out.copy_to_host(), expected)


def test_dynamic_shared_memory(device):
    a = np.arange(128, dtype=np.float32)
    out = gpu.device_array_like(a)
    K.dynamic_reverse[4, 32, 0, 32 * 4](gpu.to_device(a), out)
    np.testing.assert_array_equal(out.copy_to_host(), a.reshape(4, 32)[:, ::-1].ravel())


def test_constant_memory(device):
    a = rng.random(64, np.float32)
    out = gpu.to_device(np.zeros_like(a))
    K.smooth[1, 64](gpu.to_device(a), out)
    expected = np.convolve(a, K.WEIGHTS[::-1], mode="same")
    np.testing.assert_allclose(out.copy_to_host()[1:-1], expected[1:-1], rtol=1e-5)


def test_block_votes(device):
    values = np.ones(64, np.float32)
    values[:32] = -1
    values[40] = -1
    out = gpu.device_array((2, 3), np.int32)
    K.vote[2, 32](gpu.to_device(values), out)
    np.testing.assert_array_equal(out.copy_to_host(), [[0, 0, 0], [31, 0, 1]])
    values[:] = 1
    K.vote[2, 32](gpu.to_device(values), out)
    np.testing.assert_array_equal(out.copy_to_host(), [[32, 1, 1], [32, 1, 1]])


def has_warps(device) -> bool:
    """Only an OpenCL device may lack them (no subgroups)."""
    return device.backend != "opencl" or not isinstance(device.dialect().warps, MissingWarps)


def warp_positions(n):
    """Position in its warp, and size of the warp, of each of the ``n`` threads of a block."""
    out = gpu.device_array((n, 2), np.int32)
    K.warp_position[1, n](out)
    return out.copy_to_host()


def test_position_in_the_warp(device):
    if not has_warps(device):
        with pytest.raises(gpu.TranslationError, match="this OpenCL device has no subgroups"):
            warp_positions(K.WARPS_BLOCK)
        return
    lanes, sizes = warp_positions(K.WARPS_BLOCK).T
    assert (sizes == sizes[0]).all() and sizes[0] > 0
    np.testing.assert_array_equal(lanes, np.arange(K.WARPS_BLOCK) % sizes[0])


def test_a_single_warp_synchronizes(device):
    a = rng.random(K.WARPS_BLOCK, np.float32)
    d_a, d_out = gpu.to_device(a), gpu.device_array_like(a)
    if not has_warps(device):
        with pytest.raises(gpu.TranslationError, match="this OpenCL device has no subgroups"):
            K.reverse_first_warp[1, a.size](d_a, d_out)
        return
    if device.backend == "cuda" and is_cuda_simulator(device.platform.module):
        with pytest.raises(gpu.CompilationError, match="simulator does not support syncwarp"):
            K.reverse_first_warp[1, a.size](d_a, d_out)
        return
    K.reverse_first_warp[1, a.size](d_a, d_out)
    size = warp_positions(a.size)[0, 1]
    expected = np.concatenate([a[:size][::-1], a[size:]])
    np.testing.assert_array_equal(d_out.copy_to_host(), expected)


def test_math_functions(device):
    x = rng.random(64, np.float32) + 0.1
    out = gpu.device_array((64, 8), np.float32)
    K.math_functions[2, 32](gpu.to_device(x), out)
    expected = np.stack([
        np.sqrt(x), np.exp(-x) + np.log(x + 1), np.sin(x) * np.cos(x) + np.arctan2(x, 2),
        x + np.minimum(x, 0.5) + np.maximum(x, 0.75), np.floor(x * 3) + x ** 2,
        x ** 1.5 + np.tanh(x) + np.abs(x - 1), np.hypot(x, 1) + np.log1p(x) + np.expm1(x),
        np.ones_like(x)], axis=1)
    np.testing.assert_allclose(out.copy_to_host(), expected, rtol=2e-5)


def test_python_integer_semantics(device):
    a = np.array([7, -7, 7, -7, 0, 5, -1, 13], np.int32)
    b = np.array([2, 2, -2, -2, 3, 5, 3, -4], np.int32)
    out = gpu.device_array((8, 8), np.int32)
    K.integer_semantics[1, 32](gpu.to_device(a), gpu.to_device(b), out)
    result = out.copy_to_host()
    np.testing.assert_array_equal(result[:, 0], a // b)
    np.testing.assert_array_equal(result[:, 1], a % b)
    np.testing.assert_array_equal(result[:, 2], (a / b) > 0)
    np.testing.assert_array_equal(result[:, 3], np.abs(a))
    np.testing.assert_array_equal(result[:, 4], (a << 2) | 1)
    np.testing.assert_array_equal(result[:, 5], np.where(b > 0, a ** 2, -(a ** 3)))
    np.testing.assert_array_equal(result[:, 6], a // 4 + a % 4)
    np.testing.assert_array_equal(result[:, 7], ~a ^ (a >> 1))


def test_control_flow(device):
    out = gpu.device_array(10, np.int64)
    K.control_flow[1, 16](9, out)
    total = 1 + 3 + 5 + 7 + 9
    np.testing.assert_array_equal(out.copy_to_host(),
                                  [-1, total, total] + [total + i for i in range(3, 10)])


def test_scalar_arguments_and_annotations(device):
    x = np.linspace(-2, 2, 20).astype(np.float32)
    out = gpu.device_array_like(x)
    K.typed_scalars[1, 32](gpu.to_device(x), np.float32(2.0), True, out)
    np.testing.assert_allclose(out.copy_to_host(), x * 2 + 1, rtol=1e-6)
    K.typed_scalars[1, 32](gpu.to_device(x), np.float32(2.0), False, out)
    np.testing.assert_array_equal(out.copy_to_host(), x.astype(np.int32))


def test_boolean_arrays(device):
    mask = gpu.to_device(np.array([True, False, True, True, False]))
    out = gpu.device_array(5, np.int32)
    K.invert_mask[1, 8](mask, out)
    np.testing.assert_array_equal(out.copy_to_host(), [1, 0, 1, 1, 0])
    np.testing.assert_array_equal(mask.copy_to_host(), [False, True, False, False, True])


def test_declared_signature_converts_scalars(device):
    a = gpu.to_device(np.arange(8, dtype=np.float32))
    K.scale_declared[1, 8](a, 0.5)
    np.testing.assert_allclose(a.copy_to_host(), np.arange(8) * 0.5)
    with pytest.raises(TypeError, match="signature"):
        K.scale_declared[1, 8](gpu.to_device(np.zeros(8, np.int32)), 0.5)


def test_forall(device):
    a = gpu.to_device(np.arange(1000, dtype=np.float32))
    K.bounded_square.forall(1000)(a, 1000)
    np.testing.assert_allclose(a.copy_to_host(), np.arange(1000, dtype=np.float32) ** 2)


def test_fastmath_option(device):
    a = rng.random(64, np.float32) + 0.5
    out = gpu.device_array_like(a)
    K.fast_rsqrt[1, 64](gpu.to_device(a), out)
    np.testing.assert_allclose(out.copy_to_host(), 1 / np.sqrt(a), rtol=1e-3)


def test_launch_on_explicit_stream_with_events(device):
    stream = gpu.stream()
    start, end = gpu.event(), gpu.event()
    a = gpu.to_device(np.ones(256, np.float32), stream=stream)
    out = gpu.device_array(256, np.float32)
    start.record(stream)
    K.vadd[1, 256, stream](a, a, out)
    end.record(stream)
    end.synchronize()
    stream.synchronize()
    np.testing.assert_array_equal(out.copy_to_host(stream=stream), 2)
    elapsed = gpu.event_elapsed_time(start, end)
    assert isinstance(elapsed, float)
    with stream.auto_synchronize():
        K.vadd[1, 256, stream](out, out, a)
    np.testing.assert_array_equal(a.copy_to_host(), 4)
