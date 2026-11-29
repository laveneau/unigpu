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
        """C call of the barrier of the warp (without semicolon)."""

    @abstractmethod
    def size(self) -> str:
        """C expression (``int``) of ``warpsize``."""

    @abstractmethod
    def lane(self) -> str:
        """C expression (``int``) of ``laneid``."""

    def kernel_parameters(self) -> List[str]:
        """Implicit kernel parameters giving the position of the thread in its warp."""
        return []

    def device_parameters(self) -> List[str]:
        """Hidden device function parameters giving the position of the thread in its warp."""
        return []

    def device_arguments(self) -> List[str]:
        """Arguments matching :meth:`device_parameters`."""
        return []

    def header(self) -> List[str]:
        """Lines added to the header of the program."""
        return []

    def build_options(self) -> Tuple[str, ...]:
        """Options that the compiler of the language needs."""
        return ()


class MissingWarps(WarpSyntax):
    """Warps of a device that has none: using them is an error.

    The barrier of the block does not replace that of the warp: the threads of the
    other warps may never reach it, and the kernel would hang.

    :param reason: why the device has no warps.
    """

    def __init__(self, reason: str):
        self._reason = reason

    def barrier(self) -> str:
        self._refuse()

    def size(self) -> str:
        self._refuse()

    def lane(self) -> str:
        self._refuse()

    def _refuse(self) -> NoReturn:
        raise TranslationError(
            f"syncwarp(), warpsize and laneid cannot be used: {self._reason} (syncthreads() "
            "replaces syncwarp() only if the whole block must synchronize)")
