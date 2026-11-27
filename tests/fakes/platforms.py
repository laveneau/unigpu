"""Fake platforms and devices (driver = simulator)."""

from __future__ import annotations

from typing import List, Sequence

from unigpu.backends.sim.driver import SimDriver
from unigpu.backends.sim.provider import grid_executor
from unigpu.core.device import Device, DeviceInfo, DeviceSpecs, DeviceType, Platform
from unigpu.core.dims import Extent3
from unigpu.core.provider import BackendUnavailableError, PlatformProvider


def make_info(name: str = "Fake", device_type: DeviceType = DeviceType.GPU, *,
              max_threads: int = 1024, shared: int = 49152, fp64: bool = True) -> DeviceInfo:
    """Fake characteristics."""
    return DeviceSpecs(name=name, vendor="Test", device_type=device_type, compute_units=2,
                      max_threads_per_block=max_threads, max_block_dims=Extent3(1024, 1024, 64),
                      shared_memory_per_block=shared, global_memory=1 << 30,
                      supports_float64=fp64)


class FakeDevice(Device["FakePlatform"]):
    """Fake device whose driver is the simulator."""

    drivers_created = 0

    def create_driver(self):
        FakeDevice.drivers_created += 1
        return SimDriver(self, grid_executor())


class FakePlatform(Platform):
    """Fake platform exposing devices of the requested types."""

    def __init__(self, backend: str, index: int, types: Sequence[DeviceType]):
        super().__init__(backend, index, (f"{backend}-platform-{index}", "Test", "1.0"))
        self._types = list(types)
        self.discoveries = 0

    def _discover_devices(self) -> List[FakeDevice]:
        self.discoveries += 1
        return [FakeDevice(self, i, make_info(f"{self.backend}{self.index}-{i}", t))
                for i, t in enumerate(self._types)]


class FakeProvider(PlatformProvider):
    """Fake provider: given platforms, or unavailable with a reason."""

    def __init__(self, backend: str, platforms: Sequence[Sequence[DeviceType]] = (),
                 unavailable: str = "", label: str = "Fake"):
        super().__init__()
        self.backend, self.label = backend, label
        self._platform_types = list(platforms)
        self._unavailable = unavailable
        self.discoveries = 0

    def _discover_platforms(self) -> List[FakePlatform]:
        self.discoveries += 1
        if self._unavailable:
            raise BackendUnavailableError(self._unavailable)
        return [FakePlatform(self.backend, i, t) for i, t in enumerate(self._platform_types)]


class BrokenProvider(PlatformProvider):
    """Provider whose driver crashes during discovery."""

    backend = "broken"
    label = "Broken"

    def _discover_platforms(self):
        raise RuntimeError("broken driver")
