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
        self._platforms: Optional[List[Platform]] = None
        self.unavailable_reason: Optional[str] = None

    def get_platforms(self) -> List[Platform]:
        """Platforms of this backend (empty list if the backend is unavailable)."""
        if self._platforms is None:
            self._platforms = [p for p in self._found_platforms() if self._devices_readable(p)]
        return list(self._platforms)

    def _found_platforms(self) -> Sequence[Platform]:
        """Platforms given by the driver; none, with the reason, if it fails."""
        try:
            return self._discover_platforms()
        except BackendUnavailableError as reason:
            self.unavailable_reason = str(reason)
        except Exception as error:
            self.unavailable_reason = f"driver error: {_describe(error)}"
        return []

    def _devices_readable(self, platform: Platform) -> bool:
        """True if the driver can enumerate the devices of ``platform``."""
        try:
            platform.get_devices()
        except Exception as error:
            self.unavailable_reason = f"driver error ({platform.name}): {_describe(error)}"
            return False
        return True

    @abstractmethod
    def _discover_platforms(self) -> Sequence[Platform]:
        """Ask the driver.

        :raises BackendUnavailableError: if the backend cannot be used.
        """

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.backend}>"


def _describe(error: Exception) -> str:
    """Format as "TypeError: message": the type helps to diagnose remotely."""
    return f"{type(error).__name__}: {error}"
