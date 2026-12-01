"""Platform registry and device lookup."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence, Tuple, Union

from ..errors import DeviceNotFoundError
from .device import Device, DeviceType, Platform
from .provider import PlatformProvider

#: Order of preference of device types for the default choice.
DEVICE_TYPE_PREFERENCE = (DeviceType.GPU, DeviceType.ACCELERATOR, DeviceType.CPU,
                          DeviceType.SIMULATOR)

DeviceSpec = Union[Device, int, str, DeviceType]


class PlatformRegistry(ABC):
    """Aggregate the platforms of every provider (in provider order)."""

    providers: Tuple[PlatformProvider, ...]

    @abstractmethod
    def get_platforms(self) -> List[Platform]:
        """List every available platform (``clGetPlatformIDs``).

        :return: platforms, in the order of the providers.
        """

    @abstractmethod
    def list_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device]:
        """List every available device.

        :param device_type: types to keep.
        :return: devices of these types, in the order of the platforms.
        """

    @abstractmethod
    def preferred_devices(self) -> List[Device]:
        """Sort the devices by preference: GPUs, accelerators, CPUs, simulator.

        :return: every available device, the best one first.
        """

    @abstractmethod
    def find(self, spec: DeviceSpec) -> Device:
        """Find the device that a value designates.

        ``spec`` can be:

        * a :class:`Device`;
        * an integer: rank in :meth:`list_devices`;
        * a :class:`DeviceType`: the best device of this type;
        * a string ``"backend"``, ``"backend:n"`` (n-th device of the backend) or
          ``"backend:platform:device"`` (e.g. ``"opencl:0:1"``).

        :param spec: value given by the user.
        :return: the device.
        :raises DeviceNotFoundError: if no device matches.
        """


class ProviderRegistry(PlatformRegistry):
    """Registry of the platforms that its providers discover.

    :param providers: provider of each backend.
    """

    def __init__(self, providers: Sequence[PlatformProvider]):
        """Keep the order of the providers, which is that of the platforms."""
        self.providers = tuple(providers)

    def get_platforms(self) -> List[Platform]:
        """Join the platforms of each provider."""
        return [p for provider in self.providers for p in provider.get_platforms()]

    def list_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device]:
        """Join the devices of each platform."""
        return [d for p in self.get_platforms() for d in p.get_devices(device_type)]

    def preferred_devices(self) -> List[Device]:
        """Keep the order of the platforms between devices of the same type."""
        rank = {t: i for i, t in enumerate(DEVICE_TYPE_PREFERENCE)}
        return sorted(self.list_devices(), key=lambda d: rank.get(d.device_type, len(rank)))

    def find(self, spec: DeviceSpec) -> Device:
        """Choose how to search from the type of ``spec`` (a boolean is refused)."""
        if isinstance(spec, Device):
            return spec
        if isinstance(spec, DeviceType):
            return self._first(spec, f"no device of type {spec.label}")
        if isinstance(spec, bool) or not isinstance(spec, (int, str)):
            raise TypeError(f"invalid device designation: {spec!r}")
        if isinstance(spec, int):
            return self._find_by_rank(spec)
        return self._find_by_name(spec)

    def _first(self, device_type: DeviceType, message: str) -> Device:
        """Find the best device of a type.

        :param device_type: types accepted.
        :param message: message of the error.
        :return: the preferred device among these types.
        :raises DeviceNotFoundError: if there is none.
        """
        candidates = [d for d in self.preferred_devices() if d.device_type & device_type]
        if not candidates:
            raise DeviceNotFoundError(message)
        return candidates[0]

    def _find_by_rank(self, rank: int) -> Device:
        """Find a device by its rank.

        :param rank: rank in :meth:`list_devices` (a negative one is refused).
        :return: the device.
        :raises DeviceNotFoundError: if there are not enough devices.
        """
        devices = self.list_devices()
        if not 0 <= rank < len(devices):
            raise DeviceNotFoundError(f"no device number {rank} ({len(devices)} available)")
        return devices[rank]

    def _find_by_name(self, spec: str) -> Device:
        """Find a device by the name of its backend, possibly followed by numbers.

        :param spec: string given by the user (upper or lower case).
        :return: the device.
        :raises DeviceNotFoundError: if no device matches.
        """
        backend, *numbers = spec.strip().lower().split(":")
        indices = _indices(spec, numbers)
        platforms = [p for p in self.get_platforms() if p.backend == backend]
        if not platforms:
            raise DeviceNotFoundError(self._missing_backend_message(backend))
        devices, device_index = _candidates(spec, platforms, indices)
        if not 0 <= device_index < len(devices):
            raise DeviceNotFoundError(f"device {spec!r} not found")
        return devices[device_index]

    def _missing_backend_message(self, backend: str) -> str:
        """Explain why a backend exposes no platform.

        :param backend: name given by the user.
        :return: known backends if this one is not one of them, otherwise the reason of its
            provider.
        """
        known = {p.backend: p for p in self.providers}
        provider = known.get(backend)
        if provider is None:
            return (f"unknown backend: {backend!r} "
                    f"(known backends: {', '.join(known)})")
        provider.get_platforms()
        reason = provider.unavailable_reason or "no device"
        return f"the {backend!r} backend ({provider.label}) is not available: {reason}"


def _indices(spec: str, numbers: Sequence[str]) -> List[int]:
    """Read the numbers of ``"backend:n"`` or ``"backend:platform:n"``.

    :param spec: string given by the user, for the error message.
    :param numbers: what follows the name of the backend.
    :return: the same numbers, as integers.
    :raises DeviceNotFoundError: if one of them is not an integer.
    """
    try:
        return [int(n) for n in numbers]
    except ValueError:
        raise DeviceNotFoundError(f"invalid device designation: {spec!r} "
                                  "(expected: backend[:n] or backend:platform:n)") from None


def _candidates(spec: str, platforms: Sequence[Platform],
                indices: Sequence[int]) -> Tuple[List[Device], int]:
    """Find the devices among which a string chooses.

    :param spec: string given by the user, for the error message.
    :param platforms: platforms of the backend.
    :param indices: numbers read by :func:`_indices`.
    :return: the devices, and the rank of the chosen one (which may not exist).
    :raises DeviceNotFoundError: if there are more than two numbers.
    """
    if len(indices) == 2:
        platform_index, device_index = indices
        matching = [p for p in platforms if p.index == platform_index]
        return (matching[0].get_devices() if matching else []), device_index
    if len(indices) <= 1:
        return [d for p in platforms for d in p.get_devices()], (indices[0] if indices else 0)
    raise DeviceNotFoundError(f"invalid device designation: {spec!r}")
