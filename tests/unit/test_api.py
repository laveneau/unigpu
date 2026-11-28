"""Public host-side functions (unit: the session, its registry, its driver, the report,
the scopes of the devices and the compiler are mocked)."""

from types import SimpleNamespace

import numpy as np
import pytest

from unigpu import api
from unigpu.compiler import types as T
from unigpu.compiler.dialects import Dialect
from unigpu.compiler.signatures import Signature
from unigpu.core.device import Device, DeviceType
from unigpu.core.driver import Driver
from unigpu.core.memory import DeviceArray
from unigpu.core.registry import PlatformRegistry
from unigpu.core.session import Session
from unigpu.dispatcher import Kernel
from unigpu.errors import DeviceNotFoundError, UnigpuError

from .mocks import mock_of, patched


@pytest.fixture
def driver():
    return mock_of(Driver)


@pytest.fixture
def session(monkeypatch, driver):
    session = mock_of(Session, registry=mock_of(PlatformRegistry))
    session.driver.return_value = driver
    monkeypatch.setattr(api, "get_session", lambda: session)
    return session


def device_of(device_type):
    return mock_of(Device, device_type=device_type)


def test_an_array_is_copied_to_the_device_of_the_session(session, driver):
    assert api.to_device([1.0, 2.0], stream=3) is driver.to_device.return_value
    host, stream = driver.to_device.call_args.args
    assert np.array_equal(host, [1.0, 2.0]) and stream == 3


def test_an_array_not_copied_is_only_allocated(session, driver):
    assert api.to_device(np.zeros((2, 3), np.int32), copy=False) is \
        driver.device_array.return_value
    driver.device_array.assert_called_once_with((2, 3), np.dtype(np.int32))


def test_an_array_is_copied_into_an_existing_device_array(session, driver):
    target = mock_of(DeviceArray)
    assert api.to_device("host", stream=2, to=target) is target
    target.copy_to_device.assert_called_once_with("host", 2)
    driver.to_device.assert_not_called()


def test_a_device_array_is_allocated_in_c_order(session, driver):
    assert api.device_array((4,), np.float32) is driver.device_array.return_value
    driver.device_array.assert_called_once_with((4,), np.float32)


@pytest.mark.parametrize("layout", [{"order": "F"}, {"strides": (8,)}])
def test_a_device_array_has_no_other_layout(session, layout):
    with pytest.raises(UnigpuError, match="only contiguous arrays in C order"):
        api.device_array((4,), **layout)


def test_a_device_array_can_take_the_shape_and_type_of_another(session, driver):
    model = SimpleNamespace(shape=(5, 6), dtype=np.int64)
    assert api.device_array_like(model) is driver.device_array.return_value
    driver.device_array.assert_called_once_with((5, 6), np.int64)


def test_the_driver_synchronizes_the_device(session, driver):
    api.synchronize()
    driver.synchronize.assert_called_once_with()


def test_streams_and_events_come_from_the_driver(session, driver):
    driver.default_stream = "default"
    assert api.stream() is driver.create_stream.return_value
    assert api.default_stream() == "default"
    assert api.event(timing=False) is driver.create_event.return_value
    driver.create_event.assert_called_once_with(False)


def test_platforms_and_devices_come_from_the_registry(session):
    assert api.get_platforms() is session.registry.get_platforms.return_value
    assert api.list_devices(DeviceType.GPU) is session.registry.list_devices.return_value
    session.registry.list_devices.assert_called_once_with(DeviceType.GPU)


def test_the_session_selects_and_gives_the_current_device(session):
    assert api.select_device("sim") is session.select_device.return_value
    session.select_device.assert_called_once_with("sim")
    assert api.get_current_device() is session.current_device.return_value


def test_closing_closes_the_session(session):
    api.close()
    session.close.assert_called_once_with()


@pytest.mark.parametrize("types, available", [
    ([DeviceType.SIMULATOR], False), ([DeviceType.SIMULATOR, DeviceType.GPU], True),
])
def test_a_device_is_available_if_it_is_not_the_simulator(session, types, available):
    session.registry.list_devices.return_value = [device_of(t) for t in types]
    assert api.is_available() is available


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(api, "describe", lambda registry: f"report of {registry!r}")


def test_detection_prints_the_report_and_the_current_device(session, report, capsys):
    session.current_device.return_value = "GPU 0"
    assert api.detect() is True
    assert capsys.readouterr().out == \
        f"report of {session.registry!r}\nCurrent device: 'GPU 0'\n"


def test_detection_fails_without_a_device(session, report, capsys):
    session.current_device.side_effect = DeviceNotFoundError("none")
    assert api.detect() is False
    assert "Current device" not in capsys.readouterr().out


def test_a_device_scope_is_over_the_session(monkeypatch, session):
    device = mock_of(Device)
    scope = patched(monkeypatch, api, "DeviceScope")
    assert api.device_scope(device) is scope.return_value
    scope.assert_called_once_with(device, session)


def test_the_list_of_devices_is_that_of_the_session():
    assert isinstance(api.gpus, api.DeviceList)


@pytest.fixture
def compiler(monkeypatch):
    """Dialects and program translation mocked: ``translate`` returns the call it got."""
    dialect = mock_of(Dialect, default_float=T.FLOAT64)
    dialects = {"metal": lambda default_float: dialect}
    monkeypatch.setattr(api, "DIALECTS", dialects)
    monkeypatch.setattr("unigpu.compiler.translate", lambda func, argtypes, target: SimpleNamespace(
        source=(func, argtypes, target)))
    return dialect


@pytest.fixture
def kernel():
    return mock_of(Kernel, py_func="py_func", signatures=())


def test_a_kernel_is_translated_for_the_types_of_example_arguments(compiler, kernel):
    kernel.argument_types.return_value = (T.INT32,)
    assert api.translate(kernel, 3, target="metal") == ("py_func", (T.INT32,), compiler)
    kernel.argument_types.assert_called_once_with((3,), T.FLOAT64)


def test_a_kernel_is_translated_for_its_first_signature(compiler, kernel):
    kernel.signatures = (mock_of(Signature, args=(T.FLOAT32,)), mock_of(Signature))
    assert api.translate(kernel, target="metal") == ("py_func", (T.FLOAT32,), compiler)


def test_a_kernel_needs_example_arguments_or_a_signature(compiler, kernel):
    with pytest.raises(UnigpuError, match="give example arguments or declare a signature"):
        api.translate(kernel, target="metal")


def test_the_target_must_be_known(compiler, kernel):
    with pytest.raises(ValueError, match=r"unknown target: 'cuda' \(targets: metal\)"):
        api.translate(kernel, target="cuda")
