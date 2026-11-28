"""Loading of the Objective-C bridge of Metal (unit: the system and the factories of the
bridges are mocked)."""

import sys
import types

import pytest

from unigpu.backends import metal as mtl
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.backends.metal.driver import MetalPlatform
from unigpu.core.provider import BackendUnavailableError, PlatformProvider

from ..mocks import mock_of


def test_outside_apple_systems(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(mtl.platform, "system", lambda: "Linux")
    with pytest.raises(BackendUnavailableError, match="Apple"):
        mtl.load_bridge()


def test_ipad_apps_reporting_their_system_differently(monkeypatch):
    monkeypatch.setattr(sys, "platform", "unknown")
    monkeypatch.setattr(mtl.platform, "system", lambda: "iPadOS")
    assert mtl.is_apple_platform()


@pytest.mark.parametrize("platform_name", ["darwin", "ios"])
def test_first_available_bridge_wins(monkeypatch, platform_name):
    monkeypatch.setattr(sys, "platform", platform_name)

    def missing():
        raise ImportError("missing")

    chosen = mock_of(ObjCBridge)
    assert mtl.load_bridge([missing, lambda: chosen]) is chosen


def test_no_objective_c_library(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")

    def missing(module):
        def factory():
            raise ImportError(f"No module named {module!r}")
        return factory

    with pytest.raises(BackendUnavailableError, match="rubicon-objc") as error:
        mtl.load_bridge([missing("Metal"), missing("_ctypes")])
    # each reason is given: here, rubicon-objc is there but Python has no ctypes
    assert "No module named 'Metal'; No module named '_ctypes'" in str(error.value)


def test_real_factories_without_the_libraries(monkeypatch):
    for module in ("Metal", "rubicon", "rubicon.objc", "objc_util"):
        monkeypatch.setitem(sys.modules, module, None)
    for factory in mtl.BRIDGE_FACTORIES:
        with pytest.raises(ImportError):
            factory()


def test_the_pyobjc_bridge_wraps_the_metal_module(monkeypatch):
    module = types.ModuleType("Metal")
    monkeypatch.setitem(sys.modules, "Metal", module)
    monkeypatch.setattr(mtl, "PyObjCBridge", lambda metal: ("bridge", metal))
    assert mtl.BRIDGE_FACTORIES[0]() == ("bridge", module)


def test_the_provider_gives_the_platform_of_its_bridge():
    bridge = mock_of(ObjCBridge)
    bridge.devices.return_value = []
    provider = mtl.MetalProvider(lambda: bridge)
    assert issubclass(mtl.MetalProvider, PlatformProvider)
    (platform,) = provider.get_platforms()
    assert isinstance(platform, MetalPlatform) and platform.bridge is bridge
