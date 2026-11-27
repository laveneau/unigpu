"""Platform registry and device lookup."""

from __future__ import annotations

from typing import List, Sequence, Union

from ..errors import DeviceNotFoundError
from .device import Device, DeviceType, Platform
from .provider import PlatformProvider

#: Order of preference of device types for the default choice.
DEVICE_TYPE_PREFERENCE = (DeviceType.GPU, DeviceType.ACCELERATOR, DeviceType.CPU,
                          DeviceType.SIMULATOR)

DeviceSpec = Union[Device, int, str, DeviceType]


class PlatformRegistry:
    """Aggregate the platforms of every provider (in provider order)."""

    def __init__(self, providers: Sequence[PlatformProvider]):
        self.providers = tuple(providers)

    def get_platforms(self) -> List[Platform]:
        """Every available platform (``clGetPlatformIDs``)."""
        return [p for provider in self.providers for p in provider.get_platforms()]

    def list_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device]:
        """Every available device, in platform order."""
        return [d for p in self.get_platforms() for d in p.get_devices(device_type)]

    def preferred_devices(self) -> List[Device]:
        """Devices sorted by preference: GPUs, accelerators, CPUs, simulator."""
        rank = {t: i for i, t in enumerate(DEVICE_TYPE_PREFERENCE)}
        return sorted(self.list_devices(), key=lambda d: rank.get(d.device_type, len(rank)))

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
        if isinstance(spec, Device):
            return spec
        if isinstance(spec, DeviceType):
            return self._first(spec, f"no device of type {spec.label}")
        if isinstance(spec, bool) or not isinstance(spec, (int, str)):
            raise TypeError(f"invalid device designation: {spec!r}")
        if isinstance(spec, int):
            devices = self.list_devices()
            if not 0 <= spec < len(devices):
                raise DeviceNotFoundError(f"no device number {spec} "
                                          f"({len(devices)} available)")
            return devices[spec]
        return self._find_by_name(spec)

    def _first(self, device_type: DeviceType, message: str) -> Device:
        candidates = [d for d in self.preferred_devices() if d.device_type & device_type]
        if not candidates:
            raise DeviceNotFoundError(message)
        return candidates[0]

    def _find_by_name(self, spec: str) -> Device:
        backend, *numbers = spec.strip().lower().split(":")
        try:
            indices = [int(n) for n in numbers]
        except ValueError:
            raise DeviceNotFoundError(f"invalid device designation: {spec!r} "
                                      "(expected: backend[:n] or backend:platform:n)") from None
        platforms = [p for p in self.get_platforms() if p.backend == backend]
        if not platforms:
            raise DeviceNotFoundError(self._missing_backend_message(backend))
        if len(indices) == 2:
            platform_index, device_index = indices
            matching = [p for p in platforms if p.index == platform_index]
            devices = matching[0].get_devices() if matching else []
        elif len(indices) <= 1:
            device_index = indices[0] if indices else 0
            devices = [d for p in platforms for d in p.get_devices()]
        else:
            raise DeviceNotFoundError(f"invalid device designation: {spec!r}")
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
