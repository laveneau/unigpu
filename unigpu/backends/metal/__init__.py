"""Metal backend: Apple GPUs, on a Mac (macOS) as well as on an iPad (iPadOS).

Kernels are translated to Metal Shading Language. To talk to Objective-C,
the backend uses the first available library:

1. PyObjC (``pip install pyobjc-framework-Metal``, macOS);
2. rubicon-objc (``pip install rubicon-objc``, pure Python: macOS, iPadOS);
3. ``objc_util``, shipped with the Pythonista app (iPadOS).
"""

from __future__ import annotations

import platform
import sys
from typing import Callable, List, Sequence

from ...core.provider import BackendUnavailableError, PlatformProvider
from .bridge import (
    CtypesBridge, ObjCBridge, PyObjCBridge, objc_property, pythonista_bridge, rubicon_bridge,
)
from .driver import MetalDevice, MetalDriver, MetalPlatform, device_info

#: Apple systems where Metal exists ("ios": iPadOS/iOS, Python ≥ 3.13).
APPLE_PLATFORMS = ("darwin", "ios")
#: Names returned by ``platform.system()``, depending on the Python app for iPad.
APPLE_SYSTEMS = ("Darwin", "iOS", "iPadOS")


def is_apple_platform() -> bool:
    """Recognize macOS, iPadOS and iOS, whatever the way Python names them.

    :return: true on one of them.
    """
    return sys.platform in APPLE_PLATFORMS or platform.system() in APPLE_SYSTEMS


def _pyobjc_bridge() -> ObjCBridge:
    """Create the PyObjC bridge.

    :return: the bridge.
    :raises ImportError: if PyObjC is not installed.
    """
    import Metal
    return PyObjCBridge(Metal)


#: Bridges tried in order.
BRIDGE_FACTORIES: Sequence[Callable[[], ObjCBridge]] = (_pyobjc_bridge, rubicon_bridge,
                                                         pythonista_bridge)


def load_bridge(factories: Sequence[Callable[[], ObjCBridge]] = BRIDGE_FACTORIES) -> ObjCBridge:
    """Create the first usable Objective-C bridge.

    :param factories: create the bridges, in order of preference.
    :return: the bridge.
    :raises BackendUnavailableError: outside macOS/iPadOS, or without an Objective-C library; the
        message then gives the reason of each failure (for instance "No module named '_ctypes'"
        if Python has no ``ctypes``).
    """
    if not is_apple_platform():
        raise BackendUnavailableError("Metal only exists on Apple devices (macOS, iPadOS)")
    reasons = []
    for factory in factories:
        try:
            return factory()
        except ImportError as error:
            reasons.append(str(error))
    raise _without_bridge(reasons)


def _without_bridge(reasons: Sequence[str]) -> BackendUnavailableError:
    """Explain that no Objective-C library is usable.

    :param reasons: message of each failure.
    :return: the error to raise.
    """
    return BackendUnavailableError("no Objective-C library: install pyobjc-framework-Metal "
                                   f"(macOS) or rubicon-objc (macOS, iPadOS) "
                                   f"[{'; '.join(reasons)}]")


class MetalProvider(PlatformProvider):
    """Discover the Metal GPUs.

    :param loader: function returning the Objective-C bridge (replaceable in tests).
    """

    backend = "metal"
    label = "Apple Metal (PyObjC, rubicon-objc or Pythonista)"

    def __init__(self, loader: Callable[[], ObjCBridge] = load_bridge):
        """Keep the loader, called at the discovery."""
        super().__init__()
        self._loader = loader

    def _discover_platforms(self) -> List[MetalPlatform]:
        """Create the only platform, if a bridge can be loaded."""
        return [MetalPlatform(self._loader())]


__all__ = ["APPLE_PLATFORMS", "APPLE_SYSTEMS", "BRIDGE_FACTORIES", "CtypesBridge", "MetalDevice",
           "MetalDriver", "MetalPlatform", "MetalProvider", "ObjCBridge", "PyObjCBridge",
           "device_info", "is_apple_platform", "load_bridge", "objc_property",
           "pythonista_bridge", "rubicon_bridge"]
