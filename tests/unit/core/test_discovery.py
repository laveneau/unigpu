"""Platforms, devices, providers, registry and session (with test doubles)."""

import pytest

from unigpu import __version__
from unigpu.core.device import DeviceType
from unigpu.core.registry import PlatformRegistry, ProviderRegistry
from unigpu.core.report import describe
from unigpu.core.scope import DeviceScope
from unigpu.core.session import (DEVICE_ENVIRONMENT_VARIABLE, CachingSession, Session,
                                 get_session)
from unigpu.errors import DeviceNotFoundError

from fakes.platforms import BrokenProvider, FakeDevice, FakePlatform, FakeProvider
from ..mocks import realizes

GPU, CPU, SIM, ACC = (DeviceType.GPU, DeviceType.CPU, DeviceType.SIMULATOR,
                      DeviceType.ACCELERATOR)


def make_registry():
    return ProviderRegistry([
        FakeProvider("cuda", unavailable="no GPU"),
        FakeProvider("opencl", [[CPU, GPU], [ACC]]),
        FakeProvider("sim", [[SIM]]),
        BrokenProvider(),
    ])


def test_device_type_flags():
    assert DeviceType.ALL & GPU and not (CPU & GPU)
    assert GPU.label == "GPU" and (GPU | CPU).label in ("CPU|GPU", "GPU|CPU", "?")


def test_platform_discovery_is_cached_and_filtered():
    provider = FakeProvider("opencl", [[CPU, GPU]])
    platforms = provider.get_platforms()
    assert provider.get_platforms() is not platforms and provider.discoveries == 1
    platform = platforms[0]
    assert [d.device_type for d in platform.get_devices()] == [CPU, GPU]
    assert [d.device_type for d in platform.get_devices(GPU)] == [GPU]
    assert platform.discoveries == 1 and "opencl:0" in repr(platform)


def test_device_properties():
    device = FakeProvider("opencl", [[CPU, GPU]]).get_platforms()[0].get_devices()[1]
    assert device.id == 1 and device.backend == "opencl" and device.key == "opencl:0:1"
    assert device.name == "opencl0-1" and device.device_type is GPU
    assert repr(device) == "<Device opencl:0:1 'opencl0-1' (GPU)>"


def test_unavailable_and_broken_providers():
    unavailable = FakeProvider("cuda", unavailable="no GPU")
    assert unavailable.get_platforms() == [] and unavailable.unavailable_reason == "no GPU"
    broken = BrokenProvider()
    assert broken.get_platforms() == [] and "broken driver" in broken.unavailable_reason
    assert "BrokenProvider" in repr(broken)


class UnreadablePlatform(FakePlatform):
    """Platform whose driver fails while enumerating the devices (Metal on iPad)."""

    def _discover_devices(self):
        raise TypeError("count() missing 1 required positional argument: 'value'")


class PartlyBrokenProvider(FakeProvider):
    def _discover_platforms(self):
        return [FakePlatform(self.backend, 0, [GPU]), UnreadablePlatform(self.backend, 1, [GPU])]


def test_a_platform_whose_devices_cannot_be_read_is_skipped():
    provider = PartlyBrokenProvider("metal")
    assert [p.index for p in provider.get_platforms()] == [0]
    assert provider.unavailable_reason == (
        "driver error (metal-platform-1): TypeError: "
        "count() missing 1 required positional argument: 'value'")


def test_a_broken_driver_does_not_hide_the_simulator():
    class OnlyBroken(FakeProvider):
        def _discover_platforms(self):
            return [UnreadablePlatform(self.backend, 0, [GPU])]

    registry = ProviderRegistry([OnlyBroken("metal"), FakeProvider("sim", [[SIM]])])
    assert [d.key for d in registry.list_devices()] == ["sim:0:0"]
    assert "metal   Fake: driver error (metal-platform-0): TypeError" in describe(registry)


def test_the_registry_of_the_providers_realizes_the_registry_of_the_platforms():
    assert realizes(ProviderRegistry, PlatformRegistry)


def test_registry_lists_platforms_and_devices():
    registry = make_registry()
    assert [p.backend for p in registry.get_platforms()] == ["opencl", "opencl", "sim"]
    assert [d.key for d in registry.list_devices()] == ["opencl:0:0", "opencl:0:1",
                                                         "opencl:1:0", "sim:0:0"]
    assert [d.key for d in registry.list_devices(CPU | SIM)] == ["opencl:0:0", "sim:0:0"]
    assert [d.key for d in registry.preferred_devices()] == ["opencl:0:1", "opencl:1:0",
                                                              "opencl:0:0", "sim:0:0"]


@pytest.mark.parametrize("spec, key", [
    (0, "opencl:0:0"), (3, "sim:0:0"), ("opencl", "opencl:0:0"), ("opencl:2", "opencl:1:0"),
    ("OpenCL:0:1", "opencl:0:1"), ("sim", "sim:0:0"), (GPU, "opencl:0:1"), (ACC, "opencl:1:0"),
])
def test_registry_find(spec, key):
    assert make_registry().find(spec).key == key


@pytest.mark.parametrize("spec, message", [
    (9, "no device number 9"), ("vulkan", "unknown backend"),
    ("cuda", "no GPU"), ("opencl:5", "not found"), ("opencl:3:0", "not found"),
    ("opencl:x", "invalid"), ("opencl:0:0:0", "invalid"),
])
def test_registry_find_errors(spec, message):
    with pytest.raises(DeviceNotFoundError, match=message):
        make_registry().find(spec)


def test_registry_find_rejects_bad_types():
    registry = make_registry()
    with pytest.raises(TypeError):
        registry.find(1.5)
    with pytest.raises(TypeError):
        registry.find(True)
    empty = ProviderRegistry([FakeProvider("sim", [])])
    with pytest.raises(DeviceNotFoundError, match="type GPU"):
        empty.find(GPU)
    assert make_registry().find(registry.list_devices()[0]) is registry.list_devices()[0]


def test_report_shows_the_largest_array_when_the_driver_limits_it():
    import dataclasses

    from unigpu.core.report import describe_device

    device = make_registry().list_devices()[0]
    assert not any("largest array" in line for line in describe_device(device, 0))
    device.info = dataclasses.replace(device.info, max_allocation=3 << 30)
    assert any(line.endswith("largest array              : 3.0 GiB")
               for line in describe_device(device, 0))


def test_report_mentions_everything():
    text = describe(make_registry())
    # the version lets you check that the latest copy of the code is running (iPad, Colab)
    assert text.startswith(f"Detected platforms and devices (unigpu {__version__}):")
    assert "Platform opencl:1" in text and "[3] sim0-0" in text
    assert "cuda    Fake: no GPU" in text and "broken" in text


class TestSession:
    def test_the_caching_session_realizes_the_session(self):
        assert realizes(CachingSession, Session)

    def test_default_device_is_the_preferred_one(self):
        session = CachingSession(make_registry(), environ={})
        assert session.current_device().key == "opencl:0:1"

    def test_environment_variable(self):
        session = CachingSession(make_registry(), environ={DEVICE_ENVIRONMENT_VARIABLE: "sim"})
        assert session.current_device().key == "sim:0:0"

    def test_no_device_at_all(self):
        session = CachingSession(ProviderRegistry([FakeProvider("sim", [])]), environ={})
        with pytest.raises(DeviceNotFoundError, match="no compute device"):
            session.current_device()

    def test_selection_and_stack(self):
        session = CachingSession(make_registry(), environ={})
        sim = session.select_device("sim")
        other = session.registry.find(0)
        session.push(other)
        assert session.current_device() is other
        assert session.pop() is other and session.current_device() is sim

    def test_drivers_are_created_once_per_device(self):
        session = CachingSession(make_registry(), environ={})
        before = FakeDevice.drivers_created
        driver = session.driver()
        assert session.driver() is driver and FakeDevice.drivers_created == before + 1
        assert session.driver(session.registry.find("sim")) is not driver
        session.close()
        assert session.driver() is not driver

    def test_the_session_is_the_stack_of_the_current_devices(self):
        session = CachingSession(make_registry(), environ={})
        device = session.registry.find("sim")
        with DeviceScope(device, session) as entered:
            assert entered is device and session.current_device() is device
        assert session.current_device().key == "opencl:0:1"

    def test_global_session_is_created_lazily(self, isolated_session):
        created = get_session(factory=make_registry)
        assert get_session() is created
