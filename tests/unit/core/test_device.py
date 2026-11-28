"""What every device derives from its platform and its characteristics, the types of devices,
and the devices of a platform (unit: the platform, the characteristics, their type, the
devices and the formatting of the sizes are mocked; the driver's creation and the discovery of
the devices are left abstract)."""

import pytest

from unigpu.core import device as module
from unigpu.core.device import Device, DeviceInfo, DeviceType, Platform
from unigpu.errors import DeviceMemoryError

from ..mocks import mock_of, patched, realization_of

GPU = mock_of(DeviceType, label="GPU")
FORMAT_BYTES = module.format_bytes


@pytest.fixture(autouse=True)
def format_bytes(monkeypatch):
    return patched(monkeypatch, module, "format_bytes", side_effect=lambda n: f"{n} bytes")


def device(max_allocation=0):
    platform = mock_of(Platform, backend="opencl", index=2)
    info = mock_of(DeviceInfo, name="Radeon", device_type=GPU, max_allocation=max_allocation)
    return realization_of(Device, platform, 1, info)


def test_a_device_is_identified_by_its_backend_its_platform_and_its_rank():
    gpu = device()
    assert (gpu.id, gpu.backend, gpu.key) == (1, "opencl", "opencl:2:1")


def test_a_device_is_described_by_its_characteristics():
    gpu = device()
    assert (gpu.name, gpu.device_type) == ("Radeon", GPU)
    assert repr(gpu) == "<Device opencl:2:1 'Radeon' (GPU)>"


@pytest.mark.parametrize("limit, nbytes", [(0, 1 << 40), (1 << 30, 1 << 30)])
def test_an_allocation_within_the_limit_of_the_driver_is_accepted(limit, nbytes):
    device(limit).check_allocation(nbytes)


def test_an_allocation_beyond_the_limit_of_the_driver_is_refused():
    with pytest.raises(DeviceMemoryError, match="cannot allocate 2 bytes on Radeon: its driver "
                                                "allows at most 1 bytes per array"):
        device(1).check_allocation(2)


@pytest.mark.parametrize("kind, label", [(DeviceType.GPU, "GPU"), (DeviceType.ALL, "ALL"),
                                         (DeviceType(0), "?")])
def test_a_type_of_device_is_named(kind, label):
    assert kind.label == label


@pytest.mark.parametrize("nbytes, text", [
    (0, "?"), (512, "512 B"), (2048, "2.0 KiB"), (3 << 30, "3.0 GiB"), (5 << 50, "5120.0 TiB"),
])
def test_a_size_in_bytes_is_given_in_a_readable_unit(nbytes, text):
    assert FORMAT_BYTES(nbytes) == text


@pytest.fixture
def devices():
    return [mock_of(Device, device_type=DeviceType.GPU),
            mock_of(Device, device_type=DeviceType.CPU)]


@pytest.fixture
def portable(devices):
    platform = realization_of(Platform, "opencl", 1, ("Portable", "POCL", "6.0"))
    platform._discover_devices.return_value = devices
    return platform


def test_a_platform_is_described_by_its_backend_its_rank_and_its_driver(portable):
    assert (portable.backend, portable.index) == ("opencl", 1)
    assert (portable.name, portable.vendor, portable.version) == ("Portable", "POCL", "6.0")
    assert repr(portable) == "<Platform opencl:1 'Portable' (6.0)>"


def test_the_devices_of_a_platform_are_discovered_once(portable, devices):
    assert portable.get_devices() == devices and portable.get_devices() == devices
    portable._discover_devices.assert_called_once_with()


@pytest.mark.parametrize("device_type, ranks", [
    (DeviceType.GPU, [0]), (DeviceType.CPU | DeviceType.GPU, [0, 1]),
    (DeviceType.ACCELERATOR, []),
])
def test_the_devices_of_a_platform_are_filtered_by_type(portable, devices, device_type, ranks):
    assert portable.get_devices(device_type) == [devices[r] for r in ranks]
