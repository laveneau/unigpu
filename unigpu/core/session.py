"""Session: current device and open drivers.

The session answers two questions: *which device are we working on?* and
*which driver (context) goes with it?* A driver is created only once per
device, when first needed.

Choice of the device, by order of priority:

1. the device of a ``with device:`` block in progress;
2. the one chosen with :meth:`Session.select_device`;
3. the ``UNIGPU_DEVICE`` environment variable (``"opencl"``, ``"cuda:1"``,
   ``"opencl:0:1"``, ``"sim"``...);
4. the best available device: GPU, then accelerator, CPU, simulator.
"""

from __future__ import annotations

import os
import threading
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Mapping, Optional

from ..errors import DeviceNotFoundError
from .device import Device
from .driver import Driver
from .registry import DeviceSpec, PlatformRegistry, ProviderRegistry

#: Environment variable designating the default device.
DEVICE_ENVIRONMENT_VARIABLE = "UNIGPU_DEVICE"


class Session(ABC):
    """Current device and cache of drivers."""

    registry: PlatformRegistry

    @abstractmethod
    def current_device(self) -> Device:
        """Current device (chosen automatically on first use).

        :raises DeviceNotFoundError: if no device is available.
        """

    @abstractmethod
    def select_device(self, spec: DeviceSpec) -> Device:
        """Choose the current device (see :meth:`PlatformRegistry.find`)."""

    @abstractmethod
    def push(self, device: Device) -> None:
        """Make ``device`` current until the matching :meth:`pop`."""

    @abstractmethod
    def pop(self) -> Device:
        """Undo the last :meth:`push`."""

    @abstractmethod
    def driver(self, device: Optional[Device] = None) -> Driver:
        """Driver of the device (the current one by default), created on first use."""

    @abstractmethod
    def close(self) -> None:
        """Close every driver and forget the chosen device (``cuda.close()``)."""


class CachingSession(Session):
    """Session that creates each driver once, with a stack of devices per thread.

    :param registry: platform registry.
    :param environ: environment read for ``UNIGPU_DEVICE``.
    """

    registry: PlatformRegistry

    def __init__(self, registry: PlatformRegistry,
                 environ: Optional[Mapping[str, str]] = None):
        self.registry = registry
        self._environ = os.environ if environ is None else environ
        self._selected: Optional[Device] = None
        self._local = threading.local()
        self._drivers: Dict[int, Driver] = {}
        self._lock = threading.Lock()

    # -- choice of the device ---------------------------------------------------------------
    def _stack(self) -> List[Device]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def current_device(self) -> Device:
        stack = self._stack()
        if stack:
            return stack[-1]
        if self._selected is None:
            self._selected = self._default_device()
        return self._selected

    def select_device(self, spec: DeviceSpec) -> Device:
        self._selected = self.registry.find(spec)
        return self._selected

    def push(self, device: Device) -> None:
        self._stack().append(device)

    def pop(self) -> Device:
        return self._stack().pop()

    def _default_device(self) -> Device:
        spec = self._environ.get(DEVICE_ENVIRONMENT_VARIABLE)
        if spec:
            return self.registry.find(spec)
        devices = self.registry.preferred_devices()
        if not devices:
            raise DeviceNotFoundError("no compute device available")
        return devices[0]

    # -- drivers ----------------------------------------------------------------------
    def driver(self, device: Optional[Device] = None) -> Driver:
        device = device or self.current_device()
        with self._lock:
            driver = self._drivers.get(id(device))
            if driver is None:
                driver = self._drivers[id(device)] = device.create_driver()
        return driver

    def close(self) -> None:
        with self._lock:
            for driver in self._drivers.values():
                driver.synchronize()
            self._drivers.clear()
        self._selected = None


_session: Optional[Session] = None
_session_lock = threading.Lock()


def _default_registry() -> PlatformRegistry:
    from ..backends import default_providers
    return ProviderRegistry(default_providers())


def get_session(factory: Callable[[], PlatformRegistry] = _default_registry) -> Session:
    """Global session (created on first use with the default providers)."""
    global _session
    with _session_lock:
        if _session is None:
            _session = CachingSession(factory())
        return _session


def set_session(session: Optional[Session]) -> Optional[Session]:
    """Replace the global session (useful for tests); returns the previous one."""
    global _session
    with _session_lock:
        previous, _session = _session, session
        return previous
