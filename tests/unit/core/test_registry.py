"""The registry of the platforms that providers discover, and how it finds a device (unit:
the providers, their platforms, the devices and the names of their types are mocked)."""

from unittest.mock import PropertyMock

import pytest

from unigpu.core.device import Device, DeviceType, Platform
from unigpu.core.provider import PlatformProvider
from unigpu.core.registry import PlatformRegistry, ProviderRegistry
from unigpu.errors import DeviceNotFoundError

from ..mocks import mock_of, realizes

CPU, GPU, SIMULATOR = DeviceType.CPU, DeviceType.GPU, DeviceType.SIMULATOR


@pytest.fixture(autouse=True)
def labels(monkeypatch):
    """The names of the types of devices."""
    monkeypatch.setattr(DeviceType, "label", PropertyMock(return_value="accelerator"))


def device(device_type):
    return mock_of(Device, device_type=device_type)


def platform(backend, index, *devices):
    platform = mock_of(Platform, backend=backend, index=index)
    platform.get_devices.side_effect = \
        lambda device_type=DeviceType.ALL: [d for d in devices if d.device_type & device_type]
    return platform


def provider(backend, *platforms, reason=None):
    provider = mock_of(PlatformProvider, backend=backend, label=f"{backend} label",
                       unavailable_reason=reason)
    provider.get_platforms.return_value = list(platforms)
    return provider


@pytest.fixture
def devices():
    """A CPU and a GPU on the first OpenCL platform, a GPU on the second, the simulator."""
    return [device(CPU), device(GPU), device(GPU), device(SIMULATOR)]


@pytest.fixture
def platforms(devices):
    cpu, gpu, second_gpu, simulator = devices
    return [platform("opencl", 0, cpu, gpu), platform("opencl", 1, second_gpu),
            platform("sim", 0, simulator)]


@pytest.fixture
def registry(platforms):
    first, second, simulator = platforms
    return ProviderRegistry([provider("opencl", first, second),
                             provider("metal", reason="no Metal device"), provider("hip"),
                             provider("sim", simulator)])


def test_the_registry_of_the_providers_realizes_the_registry_of_the_platforms():
    assert realizes(ProviderRegistry, PlatformRegistry)


def test_the_platforms_are_those_of_every_provider(registry, platforms):
    assert registry.get_platforms() == platforms
    assert [p.backend for p in registry.providers] == ["opencl", "metal", "hip", "sim"]


def test_the_devices_are_those_of_every_platform(registry, devices):
    assert registry.list_devices() == devices
    assert registry.list_devices(GPU) == devices[1:3]


def test_the_preferred_devices_are_the_gpus_then_the_cpus_then_the_simulator(registry, devices):
    cpu, gpu, second_gpu, simulator = devices
    assert registry.preferred_devices() == [gpu, second_gpu, cpu, simulator]


def test_a_device_of_unknown_type_comes_last(registry, platforms, devices):
    odd = device(CPU | GPU)
    platforms[0].get_devices.side_effect = lambda device_type=DeviceType.ALL: [odd, devices[0]]
    assert registry.preferred_devices()[-2:] == [devices[3], odd]


def test_a_device_designates_itself(registry):
    chosen = device(GPU)
    assert registry.find(chosen) is chosen


@pytest.mark.parametrize("spec, rank", [(CPU, 0), (GPU, 1), (CPU | GPU, 1), (SIMULATOR, 3)])
def test_a_type_designates_the_preferred_device_of_that_type(registry, devices, spec, rank):
    assert registry.find(spec) is devices[rank]


def test_a_type_must_have_a_device(registry):
    with pytest.raises(DeviceNotFoundError, match="no device of type accelerator"):
        registry.find(DeviceType.ACCELERATOR)


@pytest.mark.parametrize("spec", [True, 1.5, None])
def test_a_designation_is_a_device_a_type_a_rank_or_a_name(registry, spec):
    with pytest.raises(TypeError, match="invalid device designation"):
        registry.find(spec)


def test_a_rank_designates_a_device_of_the_list(registry, devices):
    assert registry.find(2) is devices[2]


@pytest.mark.parametrize("rank", [4, -1])
def test_a_rank_must_be_within_the_list(registry, rank):
    with pytest.raises(DeviceNotFoundError, match=rf"no device number {rank} \(4 available\)"):
        registry.find(rank)


@pytest.mark.parametrize("spec, rank", [
    ("opencl", 0), ("opencl:1", 1), ("opencl:2", 2), (" OpenCL:0:1 ", 1), ("opencl:1:0", 2),
    ("sim", 3),
])
def test_a_name_designates_a_device_of_a_backend(registry, devices, spec, rank):
    assert registry.find(spec) is devices[rank]


@pytest.mark.parametrize("spec", ["opencl:3", "opencl:5:0", "opencl:1:1"])
def test_a_name_must_designate_an_existing_device(registry, spec):
    with pytest.raises(DeviceNotFoundError, match=f"device '{spec}' not found"):
        registry.find(spec)


@pytest.mark.parametrize("spec", ["opencl:x", "opencl:0:0:0"])
def test_a_name_has_at_most_two_numbers(registry, spec):
    with pytest.raises(DeviceNotFoundError, match=f"invalid device designation: '{spec}'"):
        registry.find(spec)


def test_a_name_must_be_that_of_a_known_backend(registry):
    with pytest.raises(DeviceNotFoundError, match=r"unknown backend: 'cuda' \(known backends: "
                                                  r"opencl, metal, hip, sim\)"):
        registry.find("cuda")


@pytest.mark.parametrize("backend, reason", [("metal", "no Metal device"), ("hip", "no device")])
def test_a_backend_without_platform_tells_why(registry, backend, reason):
    with pytest.raises(DeviceNotFoundError, match=f"the '{backend}' backend \\({backend} label\\) "
                                                  f"is not available: {reason}"):
        registry.find(backend)
