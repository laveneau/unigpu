"""Loading of the Objective-C bridge of Metal, and the name of the system (unit: the
system and the factories of the bridges are mocked)."""

import sys
import types

import pytest

from unigpu.backends import metal as mtl
from unigpu.backends.metal import driver as metal_driver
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
    assert mtl._pyobjc_bridge() == ("bridge", module)


def test_the_provider_gives_the_platform_of_its_bridge():
    bridge = mock_of(ObjCBridge)
    bridge.devices.return_value = []
    provider = mtl.MetalProvider(lambda: bridge)
    assert issubclass(mtl.MetalProvider, PlatformProvider)
    (platform,) = provider.get_platforms()
    assert isinstance(platform, MetalPlatform) and platform.bridge is bridge


@pytest.mark.parametrize("system, release, machine, mac_release, expected", [
    ("iPadOS", "18.1", "arm64", "", "iPadOS 18.1"),         # Python ≥ 3.13 for iOS
    ("Darwin", "24.1.0", "iPad16,3", "18.1", "iPadOS 18.1"),  # Pythonista, Code App…
    ("Darwin", "24.1.0", "iPhone17,1", "", "iOS"),
    ("Darwin", "24.1.0", "arm64", "15.1", "macOS 15.1"),
    ("Linux", "6.1", "x86_64", "", "Linux-6.1"),
])
def test_system_version(monkeypatch, system, release, machine, mac_release, expected):
    for name, value in (("system", system), ("release", release), ("machine", machine),
                        ("mac_ver", (mac_release, ("", "", ""), "")),
                        ("platform", f"{system}-{release}")):
        monkeypatch.setattr(metal_driver.platform, name, lambda value=value: value)
    assert metal_driver._system_version() == expected
