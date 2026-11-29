"""Discovery of the numba devices (unit: numba's module and its devices, which have no Python
interface, are plain mocks; the specifications, the dimensions, the packages, the detection of
the simulator and the devices, platforms and providers made by each class are mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from unigpu.backends.numba_backend import discovery
from unigpu.backends.numba_backend.discovery import (CUDA_PACKAGE, DEFAULT_BLOCK_DIMS,
                                                     DEFAULT_MAX_THREADS, DEFAULT_SHARED_MEMORY,
                                                     HIP_PACKAGE, NumbaDevice, NumbaPackage,
                                                     NumbaPlatform, NumbaProvider,
                                                     PackageDescription)
from unigpu.backends.numba_backend.limitations import (CUDA_SIMULATOR_LIMITATIONS,
                                                       HIP_LIMITATIONS, NO_LIMITATIONS,
                                                       Limitations)
from unigpu.core.device import DeviceInfo, DeviceType
from unigpu.core.provider import PlatformProvider

from ..mocks import mock_of, patched, realizes


class Refused:
    """Device whose driver refuses to give its characteristics."""

    id = 2

    def __getattr__(self, name):
        raise RuntimeError(f"CUDA_ERROR_INVALID_VALUE ({name})")


def gpu(**attributes):
    """numba device with ``attributes``."""
    return SimpleNamespace(**attributes)


def cuda(*devices, memory=(0, 8 << 30)):
    """``numba.cuda`` with ``devices``; each context gives ``memory``."""
    module = MagicMock(name="numba.cuda")
    module.list_devices.return_value = list(devices)
    module.current_context.return_value.get_memory_info.return_value = memory
    module.runtime.get_version.return_value = (12, 4)
    return module


def package(backend="cuda"):
    """Mock of a numba package."""
    return mock_of(NumbaPackage, backend=backend, label=f"{backend} label",
                   platform_name=f"{backend} platform", vendor="vendor",
                   limitations=mock_of(Limitations),
                   simulator_limitations=mock_of(Limitations))


@pytest.fixture(autouse=True)
def simulator(monkeypatch):
    """numba's module is not its simulator, unless the test says so."""
    return patched(monkeypatch, discovery, "is_cuda_simulator", return_value=False)


@pytest.fixture
def specs(monkeypatch):
    """The specifications and the dimensions read are what they are given."""
    patched(monkeypatch, discovery, "Extent3", side_effect=lambda *axes: axes)
    return patched(monkeypatch, discovery, "DeviceSpecs",
                   side_effect=lambda **fields: SimpleNamespace(**fields))


def test_the_characteristics_of_a_device_are_read_from_numba(specs):
    raw = gpu(name=b"Tesla T4", id=0, MULTIPROCESSOR_COUNT=40, MAX_THREADS_PER_BLOCK=1024,
              MAX_BLOCK_DIM_X=1024, MAX_BLOCK_DIM_Y=1024, MAX_BLOCK_DIM_Z=64,
              MAX_SHARED_MEMORY_PER_BLOCK=49152, compute_capability=(7, 5),
              get_memory_info=lambda: (1, 16 << 30))
    info = discovery.device_info(cuda(), raw, "NVIDIA")
    assert (info.name, info.vendor, info.compute_units) == ("Tesla T4", "NVIDIA", 40)
    assert (info.max_block_dims, info.compute_capability) == ((1024, 1024, 64), (7, 5))
    assert info.global_memory == 16 << 30 and info.supports_float64
    assert info.device_type is DeviceType.GPU


def test_the_missing_characteristics_have_default_values(specs):
    info = discovery.device_info(cuda(), Refused(), "AMD")
    assert info.name == "GPU 2" and info.compute_units == 0
    assert (info.max_threads_per_block, info.max_block_dims, info.shared_memory_per_block) == \
        (DEFAULT_MAX_THREADS, DEFAULT_BLOCK_DIMS, DEFAULT_SHARED_MEMORY)
    assert info.compute_capability is None and info.global_memory == 0


def test_the_memory_is_read_in_the_context_of_the_gpu(specs):
    module = cuda(memory=(1, 4 << 30))
    assert discovery.device_info(module, gpu(name="GPU", id=3), "NVIDIA").global_memory == 4 << 30
    module.gpus.__getitem__.assert_called_once_with(3)


def test_the_packages_are_described():
    assert realizes(PackageDescription, NumbaPackage)
    assert (CUDA_PACKAGE.backend, CUDA_PACKAGE.limitations) == ("cuda", NO_LIMITATIONS)
    assert (HIP_PACKAGE.backend, HIP_PACKAGE.limitations) == ("hip", HIP_LIMITATIONS)
    assert CUDA_PACKAGE.simulator_limitations is CUDA_SIMULATOR_LIMITATIONS
    assert HIP_PACKAGE.simulator_limitations is HIP_LIMITATIONS


def test_a_device_is_described_by_numba_and_drives_it(monkeypatch):
    info = patched(monkeypatch, discovery, "device_info", return_value=mock_of(DeviceInfo))
    driver = patched(monkeypatch, discovery, "NumbaDriver")
    platform = mock_of(NumbaPlatform, module=cuda(), vendor="AMD",
                       limitations=mock_of(Limitations))
    raw = gpu(id=0)
    device = NumbaDevice(platform, 0, raw)
    assert device.raw is raw and device.info is info.return_value
    info.assert_called_once_with(platform.module, raw, "AMD")
    assert device.create_driver() is driver.return_value
    driver.assert_called_once_with(device, platform.module, platform.limitations)


def test_the_platform_holds_the_devices_of_numba(monkeypatch):
    device = patched(monkeypatch, discovery, "NumbaDevice",
                     return_value=mock_of(NumbaDevice, device_type=DeviceType.GPU))
    first, second = gpu(id=0), gpu(id=1)
    described = package()
    platform = NumbaPlatform(described, cuda(first, second))
    assert platform.get_devices() == [device.return_value] * 2
    assert device.call_args_list == [((platform, 0, first),), ((platform, 1, second),)]
    assert (platform.name, platform.version) == ("cuda platform", "12.4")
    assert platform.limitations is described.limitations


def test_the_simulator_of_numba_has_its_own_limitations(simulator):
    simulator.return_value = True
    described = package()
    assert NumbaPlatform(described, cuda()).limitations is described.simulator_limitations


@pytest.mark.parametrize("simulated, version", [(True, "simulator"), (False, "?")])
def test_the_version_of_the_runtime_may_be_unknown(simulated, version, simulator):
    module = cuda()
    module.runtime.get_version.side_effect = RuntimeError("no runtime")
    simulator.return_value = simulated
    assert NumbaPlatform(package(), module).version == version
    simulator.assert_called_with(module)


@pytest.fixture
def platform(monkeypatch):
    return patched(monkeypatch, discovery, "NumbaPlatform")


def test_the_provider_gives_the_platform_of_its_package(platform):
    module, described = cuda(), package()
    provider = NumbaProvider(described, lambda: module)
    assert provider.get_platforms() == [platform.return_value]
    platform.assert_called_once_with(described, module)
    assert issubclass(NumbaProvider, PlatformProvider)
    assert (provider.backend, provider.label) == ("cuda", "cuda label")


def test_without_gpu_the_package_is_unavailable(platform):
    module = cuda()
    module.is_available.return_value = False
    provider = NumbaProvider(package(), lambda: module)
    assert provider.get_platforms() == []
    assert provider.unavailable_reason == "no GPU detected by the driver"
    platform.assert_not_called()


@pytest.mark.parametrize("simulated", [True, False])
def test_the_simulator_of_numba_is_completed(monkeypatch, platform, simulator, simulated):
    completed = patched(monkeypatch, discovery, "patch_cuda_simulator")
    simulator.return_value = simulated
    module = cuda()
    NumbaProvider(package(), lambda: module).get_platforms()
    assert completed.call_args_list == ([((module,),)] if simulated else [])


@pytest.mark.parametrize("factory, described", [(discovery.cuda_provider, CUDA_PACKAGE),
                                                (discovery.hip_provider, HIP_PACKAGE)])
def test_each_package_has_its_provider(monkeypatch, factory, described):
    provider = patched(monkeypatch, discovery, "NumbaProvider")
    loader = cuda
    assert factory(loader) is provider.return_value
    provider.assert_called_once_with(described, loader)
