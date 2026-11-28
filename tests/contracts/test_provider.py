"""Contract of the platform providers: what the registry may expect of every backend
(Liskov substitution), checked on each realization. The libraries of the backends are
mocked."""

from types import SimpleNamespace
from unittest.mock import Mock

from unigpu.backends.metal import MetalProvider, ObjCBridge
from unigpu.backends.numba_backend.discovery import CUDA_PACKAGE, NumbaProvider
from unigpu.backends.opencl import OpenCLProvider
from unigpu.backends.sim.provider import SimProvider
from unigpu.core.provider import BackendUnavailableError, PlatformProvider

from unit.mocks import mock_of, realizes


class ProviderContract:
    """What every provider guarantees; a realization gives an available provider."""

    def available(self) -> PlatformProvider:
        raise NotImplementedError

    def test_it_is_a_provider(self):
        assert realizes(type(self.available()), PlatformProvider)

    def test_its_backend_is_named_and_described(self):
        provider = self.available()
        assert provider.backend != "?" and provider.label != "?"
        assert provider.backend in repr(provider)

    def test_an_available_backend_gives_its_platforms_ranked_by_index(self):
        provider = self.available()
        platforms = provider.get_platforms()
        assert platforms and provider.unavailable_reason is None
        assert all(p.backend == provider.backend for p in platforms)
        assert [p.index for p in platforms] == list(range(len(platforms)))

    def test_the_platforms_are_discovered_once_and_given_as_a_copy(self):
        provider = self.available()
        platforms = provider.get_platforms()
        platforms.clear()
        again = provider.get_platforms()
        assert again and all(a is b for a, b in zip(again, provider.get_platforms()))


class LoadedProviderContract(ProviderContract):
    """What a provider whose backend needs a library guarantees; a realization gives the
    provider using a loader and the mocked library whose devices are listed by a function."""

    def provider(self, loader) -> PlatformProvider:
        raise NotImplementedError

    def library(self, list_devices):
        raise NotImplementedError

    def available(self):
        library = self.library(Mock(return_value=[]))
        return self.provider(lambda: library)

    def test_the_library_is_loaded_once(self):
        loader = Mock(return_value=self.library(Mock(return_value=[])))
        provider = self.provider(loader)
        provider.get_platforms()
        provider.get_platforms()
        loader.assert_called_once_with()

    def test_a_missing_library_gives_no_platform_and_says_why(self):
        provider = self.provider(Mock(side_effect=BackendUnavailableError("not installed")))
        assert provider.get_platforms() == []
        assert provider.unavailable_reason == "not installed"

    def test_a_failing_library_gives_no_platform_and_says_why(self):
        provider = self.provider(Mock(side_effect=RuntimeError("broken")))
        assert provider.get_platforms() == []
        assert provider.unavailable_reason == "driver error: RuntimeError: broken"

    def test_a_platform_whose_devices_cannot_be_listed_is_set_aside(self):
        library = self.library(Mock(side_effect=OSError("no device")))
        provider = self.provider(lambda: library)
        assert provider.get_platforms() == []
        assert "driver error" in provider.unavailable_reason
        assert "OSError: no device" in provider.unavailable_reason


class TestSimProvider(ProviderContract):
    def available(self):
        return SimProvider()


class TestOpenCLProvider(LoadedProviderContract):
    def provider(self, loader):
        return OpenCLProvider(loader)

    def library(self, list_devices):
        platform = SimpleNamespace(name="GPU ", vendor="Vendor ", version="OpenCL 3.0 ",
                                   get_devices=list_devices)
        return SimpleNamespace(get_platforms=lambda: [platform],
                               Error=type("Error", (Exception,), {}))


class TestMetalProvider(LoadedProviderContract):
    def provider(self, loader):
        return MetalProvider(loader)

    def library(self, list_devices):
        return mock_of(ObjCBridge, name="PyObjC", devices=list_devices)


class TestNumbaProvider(LoadedProviderContract):
    def provider(self, loader):
        return NumbaProvider(CUDA_PACKAGE, loader)

    def library(self, list_devices):
        return SimpleNamespace(is_available=lambda: True, list_devices=list_devices,
                               runtime=SimpleNamespace(get_version=lambda: (12, 4)))

