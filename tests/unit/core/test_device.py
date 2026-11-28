"""What every device derives from its platform and its characteristics (unit: the platform
and the characteristics are mocked, the driver's creation is left abstract)."""

import pytest

from unigpu.core.device import Device, DeviceInfo, DeviceType, Platform
from unigpu.errors import DeviceMemoryError

from ..mocks import mock_of, realization_of


def device(max_allocation=0):
    platform = mock_of(Platform, backend="opencl", index=2)
    info = mock_of(DeviceInfo, name="Radeon", device_type=DeviceType.GPU,
                   max_allocation=max_allocation)
    return realization_of(Device, platform, 1, info)


def test_a_device_is_identified_by_its_backend_its_platform_and_its_rank():
    gpu = device()
    assert (gpu.id, gpu.backend, gpu.key) == (1, "opencl", "opencl:2:1")


def test_a_device_is_described_by_its_characteristics():
    gpu = device()
    assert (gpu.name, gpu.device_type) == ("Radeon", DeviceType.GPU)
    assert repr(gpu) == "<Device opencl:2:1 'Radeon' (GPU)>"


@pytest.mark.parametrize("limit, nbytes", [(0, 1 << 40), (1 << 30, 1 << 30)])
def test_an_allocation_within_the_limit_of_the_driver_is_accepted(limit, nbytes):
    device(limit).check_allocation(nbytes)


def test_an_allocation_beyond_the_limit_of_the_driver_is_refused():
    with pytest.raises(DeviceMemoryError, match=r"cannot allocate 2\.0 GiB on Radeon: its driver "
                                                r"allows at most 1\.0 GiB per array"):
        device(1 << 30).check_allocation(2 << 30)
