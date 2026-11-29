"""Contract of the platforms and of their devices: what the registry, the selection of a
device and the drivers may expect of every backend (Liskov substitution), checked on each
realization. The libraries of the backends and their devices are fakes; the characteristics
of a device are those that its fake gives."""

from types import SimpleNamespace

import pytest

from unigpu.backends import opencl
from unigpu.backends.metal import driver as metal
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import MetalPlatform
from unigpu.backends.numba_backend import discovery as numba
from unigpu.backends.numba_backend.discovery import CUDA_PACKAGE, NumbaPlatform
from unigpu.backends.opencl import OpenCLPlatform
from unigpu.backends.sim.provider import SimPlatform
from unigpu.core.device import Device, DeviceSpecs, DeviceType, Platform
from unigpu.core.dims import Extent3
from unigpu.core.driver import Driver
from unigpu.errors import DeviceMemoryError

from fakes.libraries import FakeNumba, FakeOpenCL, Queue
from unit.mocks import mock_of, realizes

LIMIT = 1 << 20
TYPES = (DeviceType.GPU, DeviceType.CPU)


def specs(raw):
    """Characteristics of the fake device ``raw``: its name and its type."""
    return DeviceSpecs(name=raw.name, vendor="Vendor", device_type=raw.device_type,
                       compute_units=2, max_threads_per_block=256,
                       max_block_dims=Extent3(256, 256, 64), shared_memory_per_block=32768,
                       global_memory=1 << 30, supports_float64=True, max_allocation=LIMIT)


def raw_devices(**attributes):
    """A fake GPU and a fake CPU of the library."""
    return [SimpleNamespace(name=f"device{i}", device_type=t, **attributes)
            for i, t in enumerate(TYPES)]


class PlatformContract:
    """What every platform and its devices guarantee; a realization gives a platform."""

    realization: type
    backend: str

    def platform(self):
        raise NotImplementedError

    def test_it_is_a_platform_of_devices(self):
        platform = self.platform()
        assert realizes(self.realization, Platform) and isinstance(platform, self.realization)
        assert all(isinstance(device, Device) for device in platform.get_devices())

    def test_it_is_named_by_its_backend_and_its_rank(self):
        platform = self.platform()
        assert (platform.backend, platform.index) == (self.backend, 0)
        assert platform.name and f"{self.backend}:0" in repr(platform)

    def test_its_devices_are_ranked_on_it(self):
        platform = self.platform()
        devices = platform.get_devices()
        assert devices and [d.index for d in devices] == list(range(len(devices)))
        assert all(d.platform is platform and d.backend == self.backend for d in devices)

    def test_its_devices_are_discovered_once(self):
        platform = self.platform()
        assert all(a is b for a, b in zip(platform.get_devices(), platform.get_devices()))

    def test_its_devices_are_filtered_by_type(self):
        platform = self.platform()
        for device in platform.get_devices():
            assert device in platform.get_devices(device.device_type)
            assert device not in platform.get_devices(DeviceType.ALL & ~device.device_type)

    def test_a_device_is_named_by_its_key(self):
        for device in self.platform().get_devices():
            assert device.key == f"{self.backend}:0:{device.index}" and device.id == device.index
            assert device.key in repr(device) and device.name == device.info.name

    def test_a_device_creates_its_driver(self):
        device = self.platform().get_devices()[0]
        driver = device.create_driver()
        assert isinstance(driver, Driver) and driver.device is device


class LimitedPlatformContract(PlatformContract):
    """A platform whose devices limit the size of a buffer (to :data:`LIMIT`)."""

    def test_a_device_refuses_the_buffers_beyond_its_limit(self):
        device = self.platform().get_devices()[0]
        device.check_allocation(LIMIT)
        with pytest.raises(DeviceMemoryError, match="at most"):
            device.check_allocation(LIMIT + 1)


class TestSimPlatform(PlatformContract):
    realization = SimPlatform
    backend = "sim"

    def platform(self):
        return SimPlatform()


class TestOpenCLPlatform(LimitedPlatformContract):
    realization = OpenCLPlatform
    backend = "opencl"

    @pytest.fixture(autouse=True)
    def described(self, monkeypatch):
        monkeypatch.setattr(opencl, "device_info", lambda cl, device: specs(device))

    def platform(self):
        def devices():
            return raw_devices(version="OpenCL 1.2 ", extensions="")

        cl_platform = SimpleNamespace(name="OpenCL ", vendor="Vendor ", version="3.0 ",
                                      get_devices=devices)
        return OpenCLPlatform(FakeOpenCL, 0, cl_platform)


class TestMetalPlatform(LimitedPlatformContract):
    realization = MetalPlatform
    backend = "metal"

    @pytest.fixture(autouse=True)
    def described(self, monkeypatch):
        monkeypatch.setattr(metal, "device_info", specs)

    def platform(self):
        devices = raw_devices(newCommandQueue=Queue)
        return MetalPlatform(mock_of(ObjCBridge, name="PyObjC", devices=lambda: devices))


class NumbaModule(FakeNumba):
    """numba module listing a GPU and a CPU, of a known runtime."""

    runtime = SimpleNamespace(get_version=lambda: (12, 4))

    def list_devices(self):
        return raw_devices()


class TestNumbaPlatform(LimitedPlatformContract):
    realization = NumbaPlatform
    backend = "cuda"

    @pytest.fixture(autouse=True)
    def described(self, monkeypatch):
        monkeypatch.setattr(numba, "device_info", lambda module, raw, vendor: specs(raw))

    def platform(self):
        return NumbaPlatform(CUDA_PACKAGE, NumbaModule())
