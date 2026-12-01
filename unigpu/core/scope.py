"""Scope of a current device: ``with gpus[1]:`` (numba's ``with cuda.gpus[1]:``)."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from .device import Device


class DeviceStack(Protocol):
    """The current devices, the last one pushed first (realized by the session)."""

    def push(self, device: Device[Any]) -> None:
        """Make a device current until the matching :meth:`pop`.

        :param device: new current device.
        """

    def pop(self) -> Device[Any]:
        """Undo the last :meth:`push`.

        :return: the device that is no longer current.
        """


class DeviceScope(AbstractContextManager):
    """Makes a device current inside a ``with`` block; otherwise behaves like the device (as numba's
    ``cuda.gpus[i]``).

    :param device: device of the scope.
    :param stack: the current devices.
    """

    def __init__(self, device: Device[Any], stack: DeviceStack):
        """Change nothing yet: only the ``with`` block makes the device current."""
        self._device = device
        self._stack = stack

    @property
    def device(self) -> Device[Any]:
        """The device of the scope."""
        return self._device

    def __enter__(self) -> Device[Any]:
        """Push the device on the stack.

        :return: the device, for ``with ... as device``.
        """
        self._stack.push(self._device)
        return self._device

    def __exit__(self, *exc_info: Any) -> None:
        """Pop the device, whether the block raised an error or not (the error is not hidden).

        :param exc_info: type, value and traceback of the error, if there is one.
        """
        self._stack.pop()

    def __getattr__(self, name: str) -> Any:
        """Give any other attribute of the device.

        :param name: name that the scope itself does not have.
        :return: value for the device.
        """
        return getattr(self._device, name)

    def __repr__(self) -> str:
        """Show the scope and its device.

        :return: text between angle brackets.
        """
        return f"<DeviceScope {self._device!r}>"
