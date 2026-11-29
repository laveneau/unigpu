"""Discovery of the OpenCL devices: characteristics, devices, platforms, provider (unit: the
specifications, the dimensions, the dialect, the translation, the driver and the devices and
platforms made by each class are mocked; PyOpenCL and its objects, which have no Python
interface, are plain mocks)."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from unigpu.backends import opencl
from unigpu.backends.opencl import OpenCLDevice, OpenCLPlatform, OpenCLProvider
from unigpu.compiler import types as T
from unigpu.core.device import DeviceInfo, DeviceType
from unigpu.core.provider import BackendUnavailableError, PlatformProvider

from ..mocks import mock_of, patched


class Error(Exception):
    """``pyopencl.Error``."""


@pytest.fixture
def cl():
    module = Mock(name="pyopencl")
    module.Error = Error
    module.device_type = SimpleNamespace(GPU=1, ACCELERATOR=2, CPU=4)
    return module


def cl_device(device_type=1, sizes=(1024, 512, 64)):
    """``pyopencl.Device`` of the given characteristics."""
    return SimpleNamespace(
        name=" GPU ", vendor=" Vendor ", type=device_type, max_compute_units=8,
        max_work_group_size=1024, max_work_item_sizes=list(sizes), local_mem_size=65536,
        global_mem_size=1 << 30, extensions="cl_khr_fp64", version=" OpenCL 3.0 ",
        driver_version=" 1.2 ", max_mem_alloc_size=1 << 28)


@pytest.fixture
def specs(monkeypatch):
    """The specifications and the dimensions read are what they are given."""
    patched(monkeypatch, opencl, "Extent3", side_effect=lambda *axes: axes)
    patched(monkeypatch, opencl, "DeviceSpecs",
            side_effect=lambda **fields: SimpleNamespace(**fields))


@pytest.mark.parametrize("flags, device_type", [(1, DeviceType.GPU), (2, DeviceType.ACCELERATOR),
                                                (4, DeviceType.CPU), (8, DeviceType.ACCELERATOR)])
def test_the_type_of_a_device_is_read_from_its_flags(cl, specs, flags, device_type):
    assert opencl.device_info(cl, cl_device(flags)).device_type is device_type


def test_the_characteristics_of_a_device_are_read_from_pyopencl(cl, specs):
    info = opencl.device_info(cl, cl_device(sizes=(256,)))
    assert (info.name, info.vendor, info.max_block_dims) == ("GPU", "Vendor", (256, 1, 1))
    assert info.driver_version == "OpenCL 3.0 — driver 1.2" and info.supports_float64
    assert (info.shared_memory_per_block, info.max_allocation) == (65536, 1 << 28)
    assert (info.compute_units, info.global_memory) == (8, 1 << 30)


@pytest.fixture
def platform(cl):
    return mock_of(OpenCLPlatform, cl=cl)


def test_a_device_is_described_by_pyopencl(monkeypatch, platform, cl):
    info = patched(monkeypatch, opencl, "device_info", return_value=mock_of(DeviceInfo))
    device = OpenCLDevice(platform, 0, "cl device")
    assert (device.cl_device, device.info) == ("cl device", info.return_value)
    info.assert_called_once_with(cl, "cl device")


@pytest.mark.parametrize("fp64, default_float", [(True, T.FLOAT64), (False, T.FLOAT32)])
def test_a_device_drives_opencl_in_its_dialect(monkeypatch, platform, cl, fp64, default_float):
    patched(monkeypatch, opencl, "device_info",
            return_value=mock_of(DeviceInfo, supports_float64=fp64))
    warps = patched(monkeypatch, opencl, "warps_of")
    dialect = patched(monkeypatch, opencl, "OpenCLDialect")
    translation = patched(monkeypatch, opencl, "translation_in")
    driver = patched(monkeypatch, opencl, "OpenCLDriver")
    device = OpenCLDevice(platform, 0, "cl device")
    assert device.create_driver() is driver.return_value
    warps.assert_called_once_with("cl device", cl.Error)
    dialect.assert_called_once_with(default_float=default_float, supports_float64=fp64,
                                    warps=warps.return_value)
    translation.assert_called_once_with(dialect.return_value)
    driver.assert_called_once_with(device, cl, translation.return_value)


def platform_of(*devices):
    """Platform of PyOpenCL holding ``devices``."""
    return SimpleNamespace(name=" POCL ", vendor=" pocl ", version=" 3.0 ",
                           get_devices=lambda: list(devices))


def test_the_platform_holds_the_devices_of_pyopencl(monkeypatch, cl):
    device = patched(monkeypatch, opencl, "OpenCLDevice",
                     return_value=mock_of(OpenCLDevice, device_type=DeviceType.GPU))
    platform = OpenCLPlatform(cl, 2, platform_of("first", "second"))
    assert platform.get_devices() == [device.return_value] * 2
    assert device.call_args_list == [((platform, 0, "first"),), ((platform, 1, "second"),)]
    assert (platform.name, platform.index, platform.cl) == ("POCL", 2, cl)


def test_the_provider_gives_every_platform_of_pyopencl(monkeypatch, cl):
    platform = patched(monkeypatch, opencl, "OpenCLPlatform")
    cl.get_platforms.return_value = ["first", "second"]
    provider = OpenCLProvider(lambda: cl)
    assert provider.get_platforms() == [platform.return_value] * 2
    assert platform.call_args_list == [((cl, 0, "first"),), ((cl, 1, "second"),)]
    assert issubclass(OpenCLProvider, PlatformProvider)


def test_without_driver_opencl_is_unavailable(cl):
    cl.get_platforms.side_effect = Error("PLATFORM_NOT_FOUND_KHR")
    provider = OpenCLProvider(lambda: cl)
    assert provider.get_platforms() == []
    assert provider.unavailable_reason == "no OpenCL driver installed (PLATFORM_NOT_FOUND_KHR)"


def test_pyopencl_is_imported_when_installed(monkeypatch):
    module = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pyopencl", module)
    assert opencl.import_pyopencl() is module


def test_without_pyopencl_opencl_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", None)
    with pytest.raises(BackendUnavailableError, match="pip install pyopencl"):
        opencl.import_pyopencl()
