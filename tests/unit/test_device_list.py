"""List of the devices, ``gpus`` (unit: the session, its registry and the devices are mocked)."""

import pytest

from unigpu.api import DeviceList
from unigpu.core.device import Device
from unigpu.core.registry import PlatformRegistry
from unigpu.core.scope import DeviceScope
from unigpu.core.session import Session

from .mocks import mock_of


@pytest.fixture
def devices():
    return [mock_of(Device), mock_of(Device)]


@pytest.fixture
def session(devices):
    session = mock_of(Session, registry=mock_of(PlatformRegistry))
    session.registry.list_devices.return_value = devices
    return session


@pytest.fixture
def gpus(session):
    return DeviceList(lambda: session)


def test_it_lists_the_devices_of_the_session(gpus, devices):
    assert len(gpus) == 2
    assert [scope.device for scope in gpus] == devices


def test_a_device_of_the_list_is_a_scope_over_the_session(gpus, session, devices):
    scope = gpus[1]
    assert isinstance(scope, DeviceScope) and scope.device is devices[1]
    with scope:
        session.push.assert_called_once_with(devices[1])
    session.pop.assert_called_once_with()


def test_the_current_device_is_that_of_the_session(gpus, session, devices):
    session.current_device.return_value = devices[0]
    assert gpus.current is devices[0]


def test_the_list_shows_its_devices(gpus, devices):
    assert repr(gpus).startswith("<DeviceList") and repr(devices[0]) in repr(gpus)
