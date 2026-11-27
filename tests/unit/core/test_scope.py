"""Scope of a current device (unit: the device and the stack of current devices are mocked)."""

import pytest

from unigpu.core.device import Device
from unigpu.core.scope import DeviceScope, DeviceStack

from ..mocks import mock_of


@pytest.fixture
def device():
    return mock_of(Device, name="Fake GPU")


@pytest.fixture
def stack():
    return mock_of(DeviceStack)


def test_the_device_is_current_inside_the_block_only(device, stack):
    with DeviceScope(device, stack) as entered:
        assert entered is device
        stack.push.assert_called_once_with(device)
        stack.pop.assert_not_called()
    stack.pop.assert_called_once_with()


def test_the_device_stops_being_current_after_an_error(device, stack):
    with pytest.raises(ValueError), DeviceScope(device, stack):
        raise ValueError("in the block")
    stack.pop.assert_called_once_with()


def test_the_scope_behaves_like_its_device(device, stack):
    scope = DeviceScope(device, stack)
    assert scope.device is device and scope.name == "Fake GPU"
    assert repr(device) in repr(scope)
