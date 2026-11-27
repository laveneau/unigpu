"""Scope of a current device: ``with gpus[1]:`` (numba's ``with cuda.gpus[1]:``)."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from .device import Device


class DeviceStack(Protocol):
    """The current devices, the last one pushed first (realized by the session)."""

    def push(self, device: Device[Any]) -> None:
        """Make ``device`` current until the matching :meth:`pop`."""

    def pop(self) -> Device[Any]:
        """Undo the last :meth:`push`."""


class DeviceScope(AbstractContextManager):
    """Makes a device current inside a ``with`` block; otherwise behaves like
    the device (as numba's ``cuda.gpus[i]``).

    :param stack: the current devices.
    """

    def __init__(self, device: Device[Any], stack: DeviceStack):
        self._device = device
        self._stack = stack

    @property
    def device(self) -> Device[Any]:
        """The device of the scope."""
        return self._device

    def __enter__(self) -> Device[Any]:
        self._stack.push(self._device)
        return self._device

    def __exit__(self, *exc_info: Any) -> None:
        self._stack.pop()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._device, name)

    def __repr__(self) -> str:
        return f"<DeviceScope {self._device!r}>"
