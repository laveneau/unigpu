"""Discovery of the platforms of a backend (unit: what the driver answers is mocked, as are
the platforms)."""

import pytest

from unigpu.core.device import Platform
from unigpu.core.provider import BackendUnavailableError, PlatformProvider

from ..mocks import mock_of, realization_of


def platform(name="POCL", error=None):
    platform = mock_of(Platform, name=name)
    platform.get_devices.side_effect = error
    return platform


@pytest.fixture
def provider():
    return realization_of(PlatformProvider)


def test_a_provider_is_available_until_its_discovery_fails(provider):
    assert provider.unavailable_reason is None and repr(provider) == \
        f"<{type(provider).__name__} ?>"


def test_the_platforms_are_discovered_once(provider):
    found = [platform(), platform()]
    provider._discover_platforms.return_value = found
    assert provider.get_platforms() == found and provider.get_platforms() == found
    provider._discover_platforms.assert_called_once_with()


def test_the_list_of_the_platforms_is_a_copy(provider):
    provider._discover_platforms.return_value = [platform()]
    provider.get_platforms().clear()
    assert len(provider.get_platforms()) == 1


@pytest.mark.parametrize("error, reason", [
    (BackendUnavailableError("pyopencl is not installed"), "pyopencl is not installed"),
    (TypeError("bad argument"), "driver error: TypeError: bad argument"),
])
def test_a_backend_that_fails_has_no_platform_and_tells_why(provider, error, reason):
    provider._discover_platforms.side_effect = error
    assert provider.get_platforms() == [] and provider.unavailable_reason == reason


def test_a_platform_whose_devices_cannot_be_read_is_set_aside(provider):
    working = platform()
    provider._discover_platforms.return_value = [platform("Broken", ValueError("no ICD")),
                                                 working]
    assert provider.get_platforms() == [working]
    assert provider.unavailable_reason == "driver error (Broken): ValueError: no ICD"

