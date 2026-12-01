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
        """Give the current device (chosen automatically on first use).

        :return: the device, by order of priority (see the module).
        :raises DeviceNotFoundError: if no device is available.
        """

    @abstractmethod
    def select_device(self, spec: DeviceSpec) -> Device:
        """Choose the current device, outside the ``with`` blocks.

        :param spec: value that designates it (see :meth:`PlatformRegistry.find`).
        :return: the device found.
        """

    @abstractmethod
    def push(self, device: Device) -> None:
        """Make a device current until the matching :meth:`pop`.

        :param device: new current device.
        """

    @abstractmethod
    def pop(self) -> Device:
        """Undo the last :meth:`push`.

        :return: the device that is no longer current.
        """

    @abstractmethod
    def driver(self, device: Optional[Device] = None) -> Driver:
        """Give the driver of a device, created on first use.

        :param device: device (the current one by default).
        :return: the same driver at each call, until :meth:`close`.
        """

    @abstractmethod
    def close(self) -> None:
        """Close every driver and forget the chosen device (``cuda.close()``)."""


class CachingSession(Session):
    """Session that creates each driver once, with a stack of devices per thread.

    :param registry: platform registry.
    :param environ: environment read for ``UNIGPU_DEVICE`` (that of the process by default).
    """

    registry: PlatformRegistry

    def __init__(self, registry: PlatformRegistry,
                 environ: Optional[Mapping[str, str]] = None):
        """Start without any chosen device nor driver."""
        self.registry = registry
        self._environ = os.environ if environ is None else environ
        self._selected: Optional[Device] = None
        self._local = threading.local()
        self._drivers: Dict[int, Driver] = {}
        self._lock = threading.Lock()

    # -- choice of the device ---------------------------------------------------------------
    def _stack(self) -> List[Device]:
        """Give the stack of the ``with`` blocks of this Python thread, created on first use.

        :return: current devices of the thread, the last one entered at the end.
        """
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def current_device(self) -> Device:
        """Read the stack of this Python thread, then the choice shared by all of them."""
        stack = self._stack()
        if stack:
            return stack[-1]
        if self._selected is None:
            self._selected = self._default_device()
        return self._selected

    def select_device(self, spec: DeviceSpec) -> Device:
        """Share the choice between all the Python threads."""
        self._selected = self.registry.find(spec)
        return self._selected

    def push(self, device: Device) -> None:
        """Push the device on the stack of this Python thread only."""
        self._stack().append(device)

    def pop(self) -> Device:
        """Pop the device from the stack of this Python thread only."""
        return self._stack().pop()

    def _default_device(self) -> Device:
        """Choose a device when the user has chosen none.

        :return: the one of ``UNIGPU_DEVICE``, otherwise the best one.
        :raises DeviceNotFoundError: if no device matches.
        """
        spec = self._environ.get(DEVICE_ENVIRONMENT_VARIABLE)
        if spec:
            return self.registry.find(spec)
        devices = self.registry.preferred_devices()
        if not devices:
            raise DeviceNotFoundError("no compute device available")
        return devices[0]

    # -- drivers ----------------------------------------------------------------------
    def driver(self, device: Optional[Device] = None) -> Driver:
        """Create the driver under a lock: two Python threads always receive the same one."""
        device = device or self.current_device()
        with self._lock:
            driver = self._drivers.get(id(device))
            if driver is None:
                driver = self._drivers[id(device)] = device.create_driver()
        return driver

    def close(self) -> None:
        """Wait for the commands of each driver before forgetting it."""
        with self._lock:
            for driver in self._drivers.values():
                driver.synchronize()
            self._drivers.clear()
        self._selected = None


_session: Optional[Session] = None
_session_lock = threading.Lock()


def _default_registry() -> PlatformRegistry:
    """Build the registry of every backend, imported only when it is needed.

    :return: registry of the default providers.
    """
    from ..backends import default_providers
    return ProviderRegistry(default_providers())


def get_session(factory: Callable[[], PlatformRegistry] = _default_registry) -> Session:
    """Give the global session, created on first use.

    :param factory: creates the registry of a new session (the default providers).
    :return: the same session at each call, until :func:`set_session`.
    """
    global _session
    with _session_lock:
        if _session is None:
            _session = CachingSession(factory())
        return _session


def set_session(session: Optional[Session]) -> Optional[Session]:
    """Replace the global session (useful for tests).

    :param session: new session, or ``None`` to create one on the next use.
    :return: the previous session, if there was one.
    """
    global _session
    with _session_lock:
        previous, _session = _session, session
        return previous
