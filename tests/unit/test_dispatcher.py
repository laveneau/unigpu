"""The ``@jit`` decorator, its kernels, device functions and launches (unit: the session,
its driver, the signatures, the types, the typing, the arguments and the configurations are
mocked)."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from unigpu import dispatcher
from unigpu.compiler import types as T
from unigpu.compiler.signatures import Signature
from unigpu.core.arguments import PreparedArguments
from unigpu.core.device import Device, DeviceInfo
from unigpu.core.driver import Driver
from unigpu.core.launch import LaunchConfig
from unigpu.core.options import JitOptions
from unigpu.core.registry import PlatformRegistry
from unigpu.core.session import Session
from unigpu.dispatcher import (ConfiguredKernel, DeviceSizedLaunch, ForAll, JitDeviceFunction,
                               JitKernel, Kernel, SessionLaunch)
from unigpu.errors import LaunchError

from .mocks import mock_of, realizes


def square(x):
    """Squared ``x``."""
    return x * x


def signature(text, args=(), accepts=False):
    sig = mock_of(Signature, args=args)
    sig.accepts.return_value = accepts
    sig.__str__.return_value = text
    return sig


def scalar_type(name):
    ty = mock_of(T.ScalarType)
    ty.__str__.return_value = name
    return ty


FLOAT32, FLOAT64 = scalar_type("float32"), scalar_type("float64")


@pytest.fixture
def parsed(monkeypatch):
    """Signatures parsed from their texts: the parser is mocked, it records its calls."""
    parser = Mock(side_effect=lambda texts: tuple(f"parsed {t}" for t in texts or ()))
    monkeypatch.setattr(dispatcher, "parse_signatures", parser)
    return parser


@pytest.fixture
def typed(monkeypatch):
    """Types inferred from the values: the inference is mocked."""
    monkeypatch.setattr(dispatcher, "typeof", lambda value, default: f"{value}:{default}")


@pytest.fixture
def session(monkeypatch):
    session = mock_of(Session, registry=mock_of(PlatformRegistry))
    monkeypatch.setattr(dispatcher, "get_session", lambda: session)
    return session


def kernel(signatures=None):
    return JitKernel(square, mock_of(JitOptions), signatures)


def test_the_realizations_of_the_interfaces():
    assert realizes(JitKernel, Kernel) and realizes(SessionLaunch, ConfiguredKernel)
    assert realizes(DeviceSizedLaunch, ForAll)


@pytest.mark.parametrize("signatures, raw", [
    (None, ()), ("void(int32)", ("void(int32)",)), (["a", "b"], ("a", "b")),
])
def test_the_declared_signatures_are_parsed(parsed, signatures, raw):
    function = kernel(signatures)
    assert function.raw_signatures == raw
    assert function.signatures == tuple(f"parsed {t}" for t in raw)


def test_a_decorated_function_wraps_the_python_function(parsed):
    function = kernel()
    assert function.py_func is square and function.__name__ == "square"
    assert function.__doc__ == "Squared ``x``."


def test_without_signature_the_types_are_inferred(parsed, typed):
    assert kernel().argument_types([1, 2.0], FLOAT32) == ("1:float32", "2.0:float32")


def test_the_types_are_those_of_the_first_accepting_signature(parsed, typed):
    function = kernel()
    function.signatures = (signature("a"), signature("b", ("B",), True),
                           signature("c", ("C",), True))
    assert function.argument_types([1], FLOAT64) == ("B",)
    function.signatures[0].accepts.assert_called_once_with(("1:float64",))


def test_arguments_must_be_accepted_by_a_signature(parsed, typed):
    function = kernel()
    function.signatures = (signature("void(int32)"), signature("void(int64)"))
    with pytest.raises(TypeError, match=r"square\(\): no declared signature \(void\(int32\), "
                                        r"void\(int64\)\) accepts these arguments \(1.5:float64\)"):
        function.argument_types([1.5], FLOAT64)


def test_a_device_function_runs_on_the_cpu(parsed):
    function = JitDeviceFunction(square, mock_of(JitOptions))
    assert function(3) == 9 and repr(function) == "<unigpu device function square>"


@pytest.fixture
def parameters(monkeypatch):
    """Launch parameters: their creation is mocked."""
    factory = Mock()
    monkeypatch.setattr(dispatcher, "LaunchParameters", factory)
    return factory.create


@pytest.mark.parametrize("config, launch", [((4, 8), ()), ((4, 8, "s"), ("s",)),
                                            ((4, 8, "s", 64), ("s", 64))])
def test_a_kernel_is_configured_by_a_subscript(parsed, parameters, config, launch):
    configured = kernel()[config]
    assert isinstance(configured, SessionLaunch) and configured.kernel.py_func is square
    parameters.assert_called_once_with((4, 8), *launch)
    assert configured.config is parameters.return_value


def test_a_kernel_is_configured_by_a_call(parsed, parameters):
    kernel().configure(4, 8, "s", 64)
    parameters.assert_called_once_with((4, 8), "s", 64)


@pytest.mark.parametrize("config", [4, (4,), (1, 2, 3, 4, 5)])
def test_a_configuration_has_two_to_four_parts(parsed, config):
    with pytest.raises(LaunchError, match=r"syntax: kernel\[griddim, blockdim"):
        kernel()[config]


def test_a_kernel_is_not_called_without_configuration(parsed):
    with pytest.raises(LaunchError, match=r"write square\[griddim, blockdim\]"):
        kernel()(1)


def test_a_forall_is_sized_at_launch(parsed):
    function = kernel()
    launch = function.forall(100, 32, "s", 16)
    assert isinstance(launch, DeviceSizedLaunch) and launch.kernel is function
    assert (launch.ntasks, launch.tpb, launch.stream, launch.sharedmem) == (100, 32, "s", 16)


def test_a_kernel_shows_its_name(parsed):
    assert repr(kernel()) == "<unigpu kernel square>"


def test_the_code_is_inspected_by_the_driver_of_the_current_device(parsed, session):
    function = kernel()
    assert function.inspect_code(1, 2) is session.driver.return_value.inspect.return_value
    session.driver.assert_called_once_with(None)
    session.driver.return_value.inspect.assert_called_once_with(function, (1, 2))


def test_the_code_is_inspected_on_a_chosen_device(parsed, session):
    kernel().inspect_code(1, device="sim")
    session.registry.find.assert_called_once_with("sim")
    session.driver.assert_called_once_with(session.registry.find.return_value)


@pytest.fixture
def driver(session):
    driver = mock_of(Driver, device=mock_of(Device, info=mock_of(DeviceInfo)))
    session.driver.return_value = driver
    return driver


@pytest.fixture
def prepared(monkeypatch):
    """Prepared arguments: their preparation is mocked, and records its calls."""
    arguments = mock_of(PreparedArguments, values=["v"])
    preparation = Mock(return_value=arguments)
    monkeypatch.setattr(dispatcher, "prepare_arguments", preparation)
    return preparation


def launch(signatures):
    target = mock_of(Kernel, signatures=signatures)
    config = mock_of(LaunchConfig, stream="s")
    SessionLaunch(target, config)("a")
    return target, config


def test_a_launch_is_checked_prepared_launched_and_finished(driver, prepared):
    target, config = launch(())
    stream = driver.resolve_stream.return_value
    config.check.assert_called_once_with(driver.device.info)
    driver.resolve_stream.assert_called_once_with("s")
    prepared.assert_called_once_with(driver, ("a",), stream)
    driver.launch.assert_called_once_with(target, config, ["v"])
    prepared.return_value.finish.assert_called_once_with(stream)
    target.argument_types.assert_not_called()


def test_a_launch_checks_the_declared_signatures(monkeypatch, driver, prepared):
    monkeypatch.setattr(dispatcher, "T", SimpleNamespace(FLOAT64=FLOAT64))
    target, _ = launch(("void(int32)",))
    target.argument_types.assert_called_once_with(["v"], FLOAT64)


def test_a_forall_launches_blocks_sized_by_the_device(monkeypatch, session):
    session.current_device.return_value = mock_of(
        Device, info=mock_of(DeviceInfo, max_threads_per_block=256))
    sizes = Mock(return_value=("grid", "block"))
    monkeypatch.setattr(dispatcher, "forall_dims", sizes)
    target = mock_of(Kernel)
    DeviceSizedLaunch(target, 100, (32, "s", 16))(1, 2)
    sizes.assert_called_once_with(100, 32, 256)
    assert target.configure.mock_calls == [call("grid", "block", "s", 16), call()(1, 2)]


@pytest.fixture
def settings(monkeypatch):
    """Options of the decorator: their reading is mocked."""
    factory = Mock()
    monkeypatch.setattr(dispatcher, "JitSettings", factory)
    return factory.from_kwargs


@pytest.mark.parametrize("device, realization", [(False, JitKernel), (True, JitDeviceFunction)])
def test_jit_decorates_a_function(parsed, settings, device, realization):
    function = dispatcher.jit(square, device=device, fastmath=True)
    assert isinstance(function, realization) and function.py_func is square
    settings.assert_called_once_with({"fastmath": True})
    assert function.options is settings.return_value and function.signatures == ()


def test_jit_with_signatures_checks_them_before_decorating(parsed, settings):
    decorator = dispatcher.jit("void(int32)")
    parsed.assert_called_once_with("void(int32)")
    function = decorator(square)
    assert isinstance(function, JitKernel) and function.raw_signatures == ("void(int32)",)
