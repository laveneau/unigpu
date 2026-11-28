"""Readable report on the platforms and devices (unit: the registry, its providers, the
platforms, the devices, their characteristics, their type and the formatting of the sizes are
mocked)."""

import pytest

from unigpu import __version__
from unigpu.core import report
from unigpu.core.device import Device, DeviceInfo, DeviceType, Platform
from unigpu.core.provider import PlatformProvider
from unigpu.core.registry import PlatformRegistry
from unigpu.core.report import describe, describe_device, describe_platform

from ..mocks import mock_of, patched


@pytest.fixture(autouse=True)
def format_bytes(monkeypatch):
    return patched(monkeypatch, report, "format_bytes", side_effect=lambda n: f"{n} bytes")


def info(**changes):
    values = {"name": "Radeon", "vendor": "AMD", "device_type": mock_of(DeviceType, label="GPU"),
              "compute_units": 32, "max_threads_per_block": 256, "max_block_dims": (256, 256, 1),
              "shared_memory_per_block": 64 << 10, "global_memory": 8 << 30,
              "supports_float64": True, "max_allocation": 0, "compute_capability": None,
              "driver_version": ""}
    values.update(changes)
    return mock_of(DeviceInfo, **values)


def device(**changes):
    return mock_of(Device, info=info(**changes), key="opencl:0:1")


def test_a_device_shows_what_every_driver_tells():
    assert describe_device(device(), 3) == [
        "    [3] Radeon — GPU (opencl:0:1)",
        "          vendor                     : AMD",
        "          compute units              : 32",
        "          threads per block (max)    : 256",
        "          block dimensions (max)     : 256 x 256 x 1",
        "          shared memory per block    : 65536 bytes",
        "          global memory              : 8589934592 bytes",
        "          float64                    : yes"]


def test_unknown_characteristics_are_marked():
    lines = describe_device(device(compute_units=0, supports_float64=False), 0)
    assert lines[2].endswith(": ?") and lines[-1].endswith(": no")


@pytest.mark.parametrize("changes, line", [
    ({"max_allocation": 2 << 30}, "largest array              : 2147483648 bytes"),
    ({"compute_capability": (8, 6)}, "compute capability         : 8.6"),
    ({"driver_version": "535.104"}, "driver                     : 535.104"),
])
def test_a_device_shows_what_only_some_drivers_tell(changes, line):
    assert describe_device(device(**changes), 0)[8:] == [f"          {line}"]


def platform(index, devices):
    platform = mock_of(Platform, backend="opencl", index=index, name="Portable",
                       vendor="POCL", version="6.0")
    platform.get_devices.return_value = devices
    return platform


def test_a_platform_shows_its_name_vendor_and_version():
    assert describe_platform(platform(1, [])) == "  Platform opencl:1 — Portable (POCL) 6.0"


def provider(platforms, reason=None):
    provider = mock_of(PlatformProvider, backend="metal", label="Apple Metal",
                       unavailable_reason=reason)
    provider.get_platforms.return_value = platforms
    return provider


@pytest.fixture
def registry():
    registry = mock_of(PlatformRegistry, providers=())
    registry.get_platforms.return_value = [platform(0, [device(), device()]),
                                           platform(1, [device()])]
    return registry


def test_the_report_numbers_the_devices_across_the_platforms(registry):
    lines = describe(registry).splitlines()
    assert lines[0] == f"Detected platforms and devices (unigpu {__version__}):"
    assert [line.split(" — ")[0] for line in lines if " — " in line] == [
        "  Platform opencl:0", "    [0] Radeon", "    [1] Radeon", "  Platform opencl:1",
        "    [2] Radeon"]
    assert "Unavailable backends:" not in lines


def test_the_report_tells_why_backends_are_unavailable(registry):
    registry.providers = (provider([]), provider([], "no Metal device"), provider(["found"]))
    assert describe(registry).splitlines()[-3:] == [
        "Unavailable backends:", "  metal   Apple Metal: no device",
        "  metal   Apple Metal: no Metal device"]
