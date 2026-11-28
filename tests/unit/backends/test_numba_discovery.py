"""Discovery of the numba devices (unit: numba's module and its devices, which have no
Python interface, are plain mocks)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from unigpu.backends.numba_backend import discovery
from unigpu.backends.numba_backend.discovery import (CUDA_PACKAGE, DEFAULT_BLOCK_DIMS,
                                                     DEFAULT_MAX_THREADS, DEFAULT_SHARED_MEMORY,
                                                     HIP_PACKAGE, NumbaDevice, NumbaPackage,
                                                     NumbaPlatform, NumbaProvider,
                                                     PackageDescription)
from unigpu.backends.numba_backend.limitations import HIP_LIMITATIONS, NO_LIMITATIONS
from unigpu.core.provider import PlatformProvider

from ..mocks import realizes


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
    del module.FakeCUDAKernel
    return module


def test_the_characteristics_of_a_device_are_read_from_numba():
    raw = gpu(name=b"Tesla T4", id=0, MULTIPROCESSOR_COUNT=40, MAX_THREADS_PER_BLOCK=1024,
              MAX_BLOCK_DIM_X=1024, MAX_BLOCK_DIM_Y=1024, MAX_BLOCK_DIM_Z=64,
              MAX_SHARED_MEMORY_PER_BLOCK=49152, compute_capability=(7, 5),
              get_memory_info=lambda: (1, 16 << 30))
    info = discovery.device_info(cuda(), raw, "NVIDIA")
    assert (info.name, info.vendor, info.compute_units) == ("Tesla T4", "NVIDIA", 40)
    assert (info.max_block_dims, info.compute_capability) == ((1024, 1024, 64), (7, 5))
    assert info.global_memory == 16 << 30 and info.supports_float64


def test_the_missing_characteristics_have_default_values():
    info = discovery.device_info(cuda(), Refused(), "AMD")
    assert info.name == "GPU 2" and info.compute_units == 0
    assert (info.max_threads_per_block, info.max_block_dims, info.shared_memory_per_block) == \
        (DEFAULT_MAX_THREADS, DEFAULT_BLOCK_DIMS, DEFAULT_SHARED_MEMORY)
    assert info.compute_capability is None and info.global_memory == 0


def test_the_memory_is_read_in_the_context_of_the_gpu():
    module = cuda(memory=(1, 4 << 30))
    assert discovery.device_info(module, gpu(name="GPU", id=3), "NVIDIA").global_memory == 4 << 30
    module.gpus.__getitem__.assert_called_once_with(3)


def test_the_packages_are_described():
    assert realizes(PackageDescription, NumbaPackage)
    assert (CUDA_PACKAGE.backend, CUDA_PACKAGE.limitations) == ("cuda", NO_LIMITATIONS)
    assert (HIP_PACKAGE.backend, HIP_PACKAGE.limitations) == ("hip", HIP_LIMITATIONS)


def test_the_platform_holds_the_devices_of_numba():
    platform = NumbaPlatform(CUDA_PACKAGE, cuda(gpu(name="first", id=0), gpu(name="second", id=1)))
    devices = platform.get_devices()
    assert [d.name for d in devices] == ["first", "second"]
    assert all(isinstance(d, NumbaDevice) for d in devices) and devices[1].raw.id == 1
    assert (platform.name, platform.version) == ("NVIDIA CUDA", "12.4")


@pytest.mark.parametrize("simulated, version", [(True, "simulator"), (False, "?")])
def test_the_version_of_the_runtime_may_be_unknown(simulated, version):
    module = cuda()
    module.runtime.get_version.side_effect = RuntimeError("no runtime")
    if simulated:
        module.FakeCUDAKernel = object
    assert NumbaPlatform(CUDA_PACKAGE, module).version == version


def test_a_device_drives_numba_with_the_limitations_of_its_package(monkeypatch):
    monkeypatch.setattr(discovery, "NumbaDriver", lambda *parts: parts)
    module = cuda(gpu(name="gpu", id=0))
    (device,) = NumbaPlatform(HIP_PACKAGE, module).get_devices()
    assert device.create_driver() == (device, module, HIP_LIMITATIONS)


def test_the_provider_gives_the_platform_of_its_package():
    module = cuda()
    provider = NumbaProvider(CUDA_PACKAGE, lambda: module)
    (platform,) = provider.get_platforms()
    assert issubclass(NumbaProvider, PlatformProvider) and platform.module is module
    assert (provider.backend, provider.label) == ("cuda", CUDA_PACKAGE.label)


def test_without_gpu_the_package_is_unavailable():
    module = cuda()
    module.is_available.return_value = False
    provider = NumbaProvider(CUDA_PACKAGE, lambda: module)
    assert provider.get_platforms() == []
    assert provider.unavailable_reason == "no GPU detected by the driver"


def test_the_simulator_of_numba_is_completed(monkeypatch):
    patched = Mock()
    monkeypatch.setattr(discovery, "patch_cuda_simulator", patched)
    module = cuda()
    module.FakeCUDAKernel = object
    NumbaProvider(CUDA_PACKAGE, lambda: module).get_platforms()
    patched.assert_called_once_with(module)


@pytest.mark.parametrize("factory, package", [(discovery.cuda_provider, CUDA_PACKAGE),
                                              (discovery.hip_provider, HIP_PACKAGE)])
def test_each_package_has_its_provider(factory, package):
    module = cuda()
    provider = factory(lambda: module)
    assert provider.backend == package.backend
    assert provider.get_platforms()[0].limitations is package.limitations
