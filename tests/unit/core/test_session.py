"""The session: current device and open drivers (unit: the registry, the devices, their
drivers, the default providers and their registry are mocked)."""

import threading

import pytest

from unigpu.core.device import Device
from unigpu.core.driver import Driver
from unigpu.core.provider import PlatformProvider
from unigpu.core import session as session_module
from unigpu.core.registry import PlatformRegistry
from unigpu.core.session import (DEVICE_ENVIRONMENT_VARIABLE, CachingSession, Session,
                                 get_session, set_session)
from unigpu.errors import DeviceNotFoundError

from ..mocks import mock_of, patched, realizes


def device():
    device = mock_of(Device)
    device.create_driver.side_effect = lambda: mock_of(Driver)
    return device


@pytest.fixture
def devices():
    return [device(), device()]


@pytest.fixture
def registry(devices):
    registry = mock_of(PlatformRegistry)
    registry.preferred_devices.return_value = devices
    return registry


@pytest.fixture
def session(registry):
    return CachingSession(registry, environ={})


def test_the_caching_session_realizes_the_session():
    assert realizes(CachingSession, Session)


def test_the_default_device_is_the_preferred_one_chosen_once(session, registry, devices):
    assert session.current_device() is devices[0] and session.current_device() is devices[0]
    registry.preferred_devices.assert_called_once_with()


def test_the_environment_designates_the_default_device(registry):
    session = CachingSession(registry, environ={DEVICE_ENVIRONMENT_VARIABLE: "opencl:1"})
    assert session.current_device() is registry.find.return_value
    registry.find.assert_called_once_with("opencl:1")


def test_the_environment_is_that_of_the_process_by_default(monkeypatch, registry):
    monkeypatch.setenv(DEVICE_ENVIRONMENT_VARIABLE, "sim")
    CachingSession(registry).current_device()
    registry.find.assert_called_once_with("sim")


def test_there_must_be_a_device(session, registry):
    registry.preferred_devices.return_value = []
    with pytest.raises(DeviceNotFoundError, match="no compute device available"):
        session.current_device()


def test_a_selected_device_becomes_current(session, registry):
    assert session.select_device("cuda") is registry.find.return_value
    registry.find.assert_called_once_with("cuda")
    assert session.current_device() is registry.find.return_value


def test_the_device_of_a_block_in_progress_comes_first(session, devices):
    session.push(devices[1])
    session.push(devices[0])
    assert session.current_device() is devices[0]
    assert session.pop() is devices[0] and session.current_device() is devices[1]


def test_each_thread_has_its_own_blocks(session, devices):
    session.push(devices[1])
    seen = []
    thread = threading.Thread(target=lambda: seen.append(session.current_device()))
    thread.start()
    thread.join()
    assert seen == [devices[0]]


def test_a_driver_is_created_once_per_device(session, devices):
    first, second = session.driver(), session.driver(devices[1])
    assert session.driver(devices[0]) is first and session.driver(devices[1]) is second
    assert first is not second
    devices[0].create_driver.assert_called_once_with()


def test_closing_synchronizes_and_forgets_the_drivers(session, devices):
    driver = session.driver()
    session.close()
    driver.synchronize.assert_called_once_with()
    assert session.driver() is not driver


def test_closing_forgets_the_chosen_device(session, registry, devices):
    session.select_device(0)
    session.close()
    assert session.current_device() is devices[0]


@pytest.fixture
def global_session():
    """The global session, restored after the test."""
    previous = set_session(None)
    yield
    set_session(previous)


def test_the_global_session_is_created_once(global_session, registry):
    created = get_session(lambda: registry)
    assert isinstance(created, CachingSession) and created.registry is registry
    assert get_session() is created


def test_the_global_session_can_be_replaced(global_session):
    replacement = mock_of(Session)
    assert set_session(replacement) is None
    assert get_session() is replacement and set_session(None) is replacement


def test_the_global_registry_holds_the_default_providers(monkeypatch, global_session):
    providers = [mock_of(PlatformProvider)]
    monkeypatch.setattr("unigpu.backends.default_providers", lambda: providers)
    registry = patched(monkeypatch, session_module, "ProviderRegistry")
    assert get_session().registry is registry.return_value
    registry.assert_called_once_with(providers)
