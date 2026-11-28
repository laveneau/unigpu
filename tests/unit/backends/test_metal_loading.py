"""Loading of the Objective-C bridge of Metal (unit: the system, the factories of the bridges,
the bridges and the platform are mocked)."""

import sys
import types

import pytest

from unigpu.backends import metal as mtl
from unigpu.backends.metal import bridge
from unigpu.backends.metal.bridge import ObjCBridge
from unigpu.core.provider import BackendUnavailableError, PlatformProvider

from ..mocks import mock_of, patched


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


def test_the_bridges_are_tried_from_pyobjc_to_pythonista():
    assert mtl.BRIDGE_FACTORIES[1:] == (bridge.rubicon_bridge, bridge.pythonista_bridge)


def test_the_pyobjc_bridge_needs_the_metal_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "Metal", None)
    with pytest.raises(ImportError):
        mtl.BRIDGE_FACTORIES[0]()


def test_the_pyobjc_bridge_wraps_the_metal_module(monkeypatch):
    module = types.ModuleType("Metal")
    monkeypatch.setitem(sys.modules, "Metal", module)
    pyobjc = patched(monkeypatch, mtl, "PyObjCBridge")
    assert mtl.BRIDGE_FACTORIES[0]() is pyobjc.return_value
    pyobjc.assert_called_once_with(module)


def test_the_provider_gives_the_platform_of_its_bridge(monkeypatch):
    platform = patched(monkeypatch, mtl, "MetalPlatform")
    loaded = mock_of(ObjCBridge)
    provider = mtl.MetalProvider(lambda: loaded)
    assert issubclass(mtl.MetalProvider, PlatformProvider)
    assert provider.get_platforms() == [platform.return_value]
    platform.assert_called_once_with(loaded)
