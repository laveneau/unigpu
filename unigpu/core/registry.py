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
        """Every available platform (``clGetPlatformIDs``)."""

    @abstractmethod
    def list_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device]:
        """Every available device, in platform order."""

    @abstractmethod
    def preferred_devices(self) -> List[Device]:
        """Devices sorted by preference: GPUs, accelerators, CPUs, simulator."""

    @abstractmethod
    def find(self, spec: DeviceSpec) -> Device:
        """Device designated by ``spec``.

        ``spec`` can be:

        * a :class:`Device`;
        * an integer: rank in :meth:`list_devices`;
        * a :class:`DeviceType`: the best device of this type;
        * a string ``"backend"``, ``"backend:n"`` (n-th device of the
          backend) or ``"backend:platform:device"`` (e.g. ``"opencl:0:1"``).

        :raises DeviceNotFoundError: if no device matches.
        """


class ProviderRegistry(PlatformRegistry):
    """Registry of the platforms that its providers discover."""

    def __init__(self, providers: Sequence[PlatformProvider]):
        self.providers = tuple(providers)

    def get_platforms(self) -> List[Platform]:
        return [p for provider in self.providers for p in provider.get_platforms()]

    def list_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device]:
        return [d for p in self.get_platforms() for d in p.get_devices(device_type)]

    def preferred_devices(self) -> List[Device]:
        rank = {t: i for i, t in enumerate(DEVICE_TYPE_PREFERENCE)}
        return sorted(self.list_devices(), key=lambda d: rank.get(d.device_type, len(rank)))

    def find(self, spec: DeviceSpec) -> Device:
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
        candidates = [d for d in self.preferred_devices() if d.device_type & device_type]
        if not candidates:
            raise DeviceNotFoundError(message)
        return candidates[0]

    def _find_by_rank(self, rank: int) -> Device:
        devices = self.list_devices()
        if not 0 <= rank < len(devices):
            raise DeviceNotFoundError(f"no device number {rank} ({len(devices)} available)")
        return devices[rank]

    def _find_by_name(self, spec: str) -> Device:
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
        known = {p.backend: p for p in self.providers}
        provider = known.get(backend)
        if provider is None:
            return (f"unknown backend: {backend!r} "
                    f"(known backends: {', '.join(known)})")
        provider.get_platforms()
        reason = provider.unavailable_reason or "no device"
        return f"the {backend!r} backend ({provider.label}) is not available: {reason}"


def _indices(spec: str, numbers: Sequence[str]) -> List[int]:
    """Numbers of ``"backend:n"`` or ``"backend:platform:n"``."""
    try:
        return [int(n) for n in numbers]
    except ValueError:
        raise DeviceNotFoundError(f"invalid device designation: {spec!r} "
                                  "(expected: backend[:n] or backend:platform:n)") from None


def _candidates(spec: str, platforms: Sequence[Platform],
                indices: Sequence[int]) -> Tuple[List[Device], int]:
    """Devices among which ``spec`` chooses, and the rank of the chosen one."""
    if len(indices) == 2:
        platform_index, device_index = indices
        matching = [p for p in platforms if p.index == platform_index]
        return (matching[0].get_devices() if matching else []), device_index
    if len(indices) <= 1:
        return [d for p in platforms for d in p.get_devices()], (indices[0] if indices else 0)
    raise DeviceNotFoundError(f"invalid device designation: {spec!r}")
