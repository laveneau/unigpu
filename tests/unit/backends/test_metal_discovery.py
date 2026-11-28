"""Discovery of the Metal devices: characteristics, devices, platform (unit: the messages to
Objective-C, the specifications, the dimensions, the dialect, the translation, the driver and
the devices made by the platform are mocked; the Objective-C objects, which have no Python
interface, are plain mocks)."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from unigpu.backends.metal import driver as metal_driver
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import MetalDevice, MetalPlatform
from unigpu.core.device import DeviceInfo, DeviceType

from ..dims_doubles import dims
from ..mocks import mock_of, patched
from .metal_doubles import patched_messages


@pytest.fixture(autouse=True)
def messages(monkeypatch):
    patched_messages(monkeypatch)


@pytest.fixture
def specs(monkeypatch):
    """The specifications are what they are given; the sizes of ``MTLSize`` are read from
    its fields."""
    patched(monkeypatch, metal_driver, "Extent3", side_effect=dims)
    patched(monkeypatch, metal_driver, "size_tuple",
            side_effect=lambda size: (size.width, size.height, size.depth))
    patched(monkeypatch, metal_driver, "DeviceSpecs",
            side_effect=lambda **fields: SimpleNamespace(**fields))


def device_object(**properties):
    """``MTLDevice`` whose properties are ``properties``."""
    device = Mock(spec=list(properties))
    for name, value in properties.items():
        getattr(device, name).return_value = value
    return device


def host(monkeypatch, system="Darwin", release="24.1.0", machine="arm64", mac_release="15.1"):
    """The host system, as the ``platform`` module describes it."""
    monkeypatch.setattr(metal_driver, "platform", SimpleNamespace(
        system=lambda: system, release=lambda: release, machine=lambda: machine,
        mac_ver=lambda: (mac_release, ("", "", ""), ""), platform=lambda: f"{system}-{release}"))


def test_the_characteristics_of_a_device_are_read_from_its_properties(monkeypatch, specs):
    host(monkeypatch)
    size = SimpleNamespace(width=512, height=256, depth=64)
    info = metal_driver.device_info(device_object(
        name="Apple M2", maxThreadsPerThreadgroup=size, maxThreadgroupMemoryLength=32768,
        recommendedMaxWorkingSetSize=1 << 30, maxBufferLength=1 << 28))
    assert (info.name, info.max_block_dims, info.max_threads_per_block) == \
        ("Apple M2", (512, 256, 64), 512)
    assert (info.shared_memory_per_block, info.global_memory, info.max_allocation) == \
        (32768, 1 << 30, 1 << 28)
    assert info.driver_version == "macOS 15.1" and not info.supports_float64
    assert (info.vendor, info.device_type) == ("Apple", DeviceType.GPU)


@pytest.mark.parametrize("system, release, machine, mac_release, expected", [
    ("iPadOS", "18.1", "arm64", "", "iPadOS 18.1"),         # Python ≥ 3.13 for iOS
    ("Darwin", "24.1.0", "iPad16,3", "18.1", "iPadOS 18.1"),  # Pythonista, Code App…
    ("Darwin", "24.1.0", "iPhone17,1", "", "iOS"),
    ("Darwin", "24.1.0", "arm64", "15.1", "macOS 15.1"),
    ("Linux", "6.1", "x86_64", "", "Linux-6.1"),
])
def test_the_driver_version_is_that_of_the_host_system(monkeypatch, specs, system, release,
                                                        machine, mac_release, expected):
    host(monkeypatch, system, release, machine, mac_release)
    info = metal_driver.device_info(device_object(
        name="Apple M2", maxThreadsPerThreadgroup=SimpleNamespace(width=1, height=1, depth=1),
        maxThreadgroupMemoryLength=32768))
    assert info.driver_version == expected


def test_the_properties_missing_on_old_systems_have_defaults(monkeypatch, specs):
    default = dims(1024, 1024, 1024)
    monkeypatch.setattr(metal_driver, "DEFAULT_THREADGROUP", default)
    info = metal_driver.device_info(device_object(
        name="Apple A12", maxThreadsPerThreadgroup=object(), maxThreadgroupMemoryLength=16384))
    assert info.max_block_dims is default and info.max_threads_per_block == 1024
    assert (info.global_memory, info.max_allocation) == (0, 0)


@pytest.fixture
def bridge():
    return mock_of(ObjCBridge, name="PyObjC")


def test_a_device_is_described_by_its_properties(monkeypatch, bridge):
    info = patched(monkeypatch, metal_driver, "device_info", return_value=mock_of(DeviceInfo))
    device = MetalDevice(mock_of(MetalPlatform, bridge=bridge), 0, "mtl")
    assert (device.mtl_device, device.info) == ("mtl", info.return_value)
    info.assert_called_once_with("mtl")


def test_a_device_drives_metal_in_its_dialect(monkeypatch, bridge):
    patched(monkeypatch, metal_driver, "device_info", return_value=mock_of(DeviceInfo))
    dialect = patched(monkeypatch, metal_driver, "MetalDialect")
    translation = patched(monkeypatch, metal_driver, "translation_in")
    driver = patched(monkeypatch, metal_driver, "MetalDriver")
    device = MetalDevice(mock_of(MetalPlatform, bridge=bridge), 0, "mtl")
    assert device.create_driver() is driver.return_value
    dialect.assert_called_once_with()
    translation.assert_called_once_with(dialect.return_value)
    driver.assert_called_once_with(device, bridge, translation.return_value)


def test_the_platform_has_the_devices_of_its_bridge(monkeypatch, bridge):
    device = patched(monkeypatch, metal_driver, "MetalDevice",
                     return_value=mock_of(MetalDevice, device_type=DeviceType.GPU))
    bridge.devices.return_value = ["first", "second"]
    platform = MetalPlatform(bridge)
    assert platform.get_devices() == [device.return_value] * 2
    assert device.call_args_list == [((platform, 0, "first"),), ((platform, 1, "second"),)]
    assert (platform.version, platform.bridge) == ("via PyObjC", bridge)
