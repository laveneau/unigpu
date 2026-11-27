"""Memory API, the same as numba.cuda, on each device."""

import numpy as np
import pytest

import unigpu as gpu

from . import kernels as K


def test_to_device_variants(device):
    host = np.arange(12, dtype=np.int32).reshape(3, 4)
    d = gpu.to_device(host)
    assert (d.shape, d.dtype, d.size, d.ndim, d.nbytes, len(d)) == ((3, 4), np.int32, 12, 2,
                                                                    48, 3)
    assert d.strides == host.strides and d.is_c_contiguous()
    empty = gpu.to_device(host, copy=False)
    assert empty.shape == host.shape and empty.dtype == host.dtype
    target = gpu.to_device(host + 1, to=empty)
    assert target is empty
    np.testing.assert_array_equal(empty.copy_to_host(), host + 1)
    assert d.device is device and device.key in repr(d)


def test_device_array_defaults_to_float64_like_numba(device):
    if not device.info.supports_float64:
        pytest.skip("no float64 on this device")
    assert gpu.device_array(4).dtype == np.float64
    assert gpu.device_array_like(np.zeros((2, 3), np.int16)).shape == (2, 3)


def test_only_c_order_is_supported(device):
    with pytest.raises(gpu.UnigpuError, match="C order"):
        gpu.device_array(4, order="F")


def test_copies_between_device_arrays(device):
    a = gpu.to_device(np.arange(8, dtype=np.float32))
    b = gpu.device_array(8, np.float32)
    b.copy_to_device(a)
    np.testing.assert_array_equal(b.copy_to_host(), np.arange(8))
    with pytest.raises(ValueError, match="size"):
        gpu.device_array(4, np.float32).copy_to_device(a)


def test_copy_to_host_into_existing_arrays(device):
    d = gpu.to_device(np.arange(6, dtype=np.float32).reshape(2, 3))
    out = np.zeros((2, 3), np.float32)
    assert d.copy_to_host(out) is out
    np.testing.assert_array_equal(out, np.arange(6).reshape(2, 3))
    strided = np.zeros((3, 2), np.float32).T
    d.copy_to_host(strided)
    np.testing.assert_array_equal(strided, np.arange(6).reshape(2, 3))
    with pytest.raises(ValueError, match="incompatible"):
        d.copy_to_host(np.zeros(6, np.float32))


def test_views_share_device_memory(device):
    d = gpu.to_device(np.arange(16, dtype=np.float32).reshape(4, 4))
    flat = d.ravel()
    K.vadd[1, 16](flat, flat, flat)
    np.testing.assert_array_equal(d.copy_to_host(), 2 * np.arange(16).reshape(4, 4))
    assert d.reshape(2, -1).shape == (2, 8) and d.reshape((8, 2)).shape == (8, 2)
    as_bytes = d.view(np.uint8)
    assert as_bytes.shape == (4, 16)


def test_zero_sized_arrays(device):
    d = gpu.to_device(np.zeros((0, 3), np.float32))
    assert d.copy_to_host().shape == (0, 3)
    d.copy_to_device(np.zeros((0, 3), np.float32))


def test_arrays_cannot_cross_devices(device):
    others = [d for d in gpu.list_devices() if d is not device]
    if not others:
        pytest.skip("a single device")
    with gpu.device_scope(others[0]):
        foreign = gpu.device_array(4, np.float32)
    with pytest.raises(gpu.UnigpuError, match="allocated on"):
        K.vadd[1, 4](foreign, foreign, foreign)
    with pytest.raises(ValueError, match="different devices"):
        gpu.device_array(4, np.float32).copy_to_device(foreign)


def test_synchronize_and_default_stream(device):
    stream = gpu.default_stream()
    assert stream.driver.device is device
    gpu.synchronize()
