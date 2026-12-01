"""How a target language synchronizes the threads of a warp, and numbers them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, NoReturn, Tuple

from ...errors import TranslationError


class WarpSyntax(ABC):
    """Barrier of a warp (``syncwarp``), its size and the lane of a thread in it.

    Only the functions that use the warps, or call one that does, receive their parameters;
    only their programs need :meth:`header` and :meth:`build_options`.
    """

    @abstractmethod
    def barrier(self) -> str:
        """Write the barrier of the warp.

        :return: C call (without semicolon).
        :raises TranslationError: if the device has no warps.
        """

    @abstractmethod
    def size(self) -> str:
        """Write ``warpsize``.

        :return: C expression (``int``).
        :raises TranslationError: if the device has no warps.
        """

    @abstractmethod
    def lane(self) -> str:
        """Write ``laneid``.

        :return: C expression (``int``).
        :raises TranslationError: if the device has no warps.
        """

    def kernel_parameters(self) -> List[str]:
        """Declare the implicit kernel parameters giving the position of the thread in its warp.

        :return: declarations; none by default.
        """
        return []

    def device_parameters(self) -> List[str]:
        """Declare the hidden device function parameters giving the position of the thread in its
        warp.

        :return: declarations; none by default.
        """
        return []

    def device_arguments(self) -> List[str]:
        """Write the arguments matching :meth:`device_parameters`.

        :return: C expressions; none by default.
        """
        return []

    def header(self) -> List[str]:
        """Write what the warps add to the header of the program.

        :return: lines; none by default.
        """
        return []

    def build_options(self) -> Tuple[str, ...]:
        """Give the options that the compiler of the language needs.

        :return: options; none by default.
        """
        return ()


class MissingWarps(WarpSyntax):
    """Warps of a device that has none: using them is an error.

    The barrier of the block does not replace that of the warp: the threads of the
    other warps may never reach it, and the kernel would hang.

    :param reason: why the device has no warps.
    """

    def __init__(self, reason: str):
        """Keep the reason, for the messages."""
        self._reason = reason

    def barrier(self) -> str:
        """Always raise the error."""
        self._refuse()

    def size(self) -> str:
        """Always raise the error."""
        self._refuse()

    def lane(self) -> str:
        """Always raise the error."""
        self._refuse()

    def _refuse(self) -> NoReturn:
        """Explain why the warps cannot be used, and when ``syncthreads()`` can replace
        ``syncwarp()``.

        :raises TranslationError: always.
        """
        raise TranslationError(
            f"syncwarp(), warpsize and laneid cannot be used: {self._reason} (syncthreads() "
            "replaces syncwarp() only if the whole block must synchronize)")
