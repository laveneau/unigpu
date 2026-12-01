"""Platform providers: one per backend (cuda, hip, metal, opencl, sim)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from .device import Platform


class BackendUnavailableError(Exception):
    """Raised by a provider whose backend cannot be used here."""


class PlatformProvider(ABC):
    """Discover the platforms of a backend.

    Discovery is lazy and cached. A missing backend (package not installed,
    no driver, wrong system) raises no error: it simply exposes no platform,
    and :attr:`unavailable_reason` explains why. Likewise, a platform whose
    driver fails while enumerating its devices is set aside: a failing
    driver must not prevent using the others (the simulator).
    """

    #: Backend name.
    backend = "?"
    #: Readable description.
    label = "?"
    #: Why the backend exposes no platform (``None``: it is available).
    unavailable_reason: Optional[str]

    def __init__(self) -> None:
        """Wait for the first request before discovering anything."""
        self._platforms: Optional[List[Platform]] = None
        self.unavailable_reason: Optional[str] = None

    def get_platforms(self) -> List[Platform]:
        """List the platforms whose devices can be read, discovered once.

        :return: a new list, empty if the backend is unavailable.
        """
        if self._platforms is None:
            self._platforms = [p for p in self._found_platforms() if self._devices_readable(p)]
        return list(self._platforms)

    def _found_platforms(self) -> Sequence[Platform]:
        """Discover the platforms, and remember the reason if the driver fails.

        :return: platforms given by the driver, none if it fails.
        """
        try:
            return self._discover_platforms()
        except BackendUnavailableError as reason:
            self.unavailable_reason = str(reason)
        except Exception as error:
            self.unavailable_reason = f"driver error: {_describe(error)}"
        return []

    def _devices_readable(self, platform: Platform) -> bool:
        """Tell whether the driver can enumerate the devices of a platform, and remember the reason
        if it cannot.

        :param platform: platform to try.
        :return: false if the driver fails.
        """
        try:
            platform.get_devices()
        except Exception as error:
            self.unavailable_reason = f"driver error ({platform.name}): {_describe(error)}"
            return False
        return True

    @abstractmethod
    def _discover_platforms(self) -> Sequence[Platform]:
        """Ask the driver for its platforms.

        :return: every platform, even without any device.
        :raises BackendUnavailableError: if the backend cannot be used.
        """

    def __repr__(self) -> str:
        """Show the class of the provider and the name of its backend.

        :return: text between angle brackets.
        """
        return f"<{type(self).__name__} {self.backend}>"


def _describe(error: Exception) -> str:
    """Format an error with its type, which helps to diagnose remotely.

    :param error: error raised by a driver.
    :return: ``"TypeError: message"``.
    """
    return f"{type(error).__name__}: {error}"
