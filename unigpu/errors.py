"""unigpu's exceptions and warnings.

Every exception derives from :class:`UnigpuError`, so that they can all be
caught at once. Messages are written for students: they say *what* to fix
and, for the translator, *where*.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Optional


class UnigpuError(Exception):
    """Base class of every unigpu error."""


class DeviceNotFoundError(UnigpuError):
    """No device matches the request (or the backend is missing)."""


class KernelContextError(UnigpuError):
    """A GPU primitive (``threadIdx``, ``syncthreads``...) is used outside a kernel."""


class LaunchError(UnigpuError):
    """Invalid launch configuration (grid, block, shared memory...)."""


class DeviceMemoryError(UnigpuError, MemoryError):
    """The device cannot allocate the array: too large for one buffer, or memory full."""


class DivergentBarrierError(UnigpuError):
    """The threads of a block wait at different barriers (simulator)."""


class DeadlockError(UnigpuError):
    """The threads of a block wait forever for a change that cannot happen (simulator)."""


class SourceLocation(ABC):
    """Position of a Python construct in the source code of a kernel."""

    filename: str
    line: int
    function: str


@dataclass(frozen=True)
class SourcePosition(SourceLocation):
    """Line of a function in its file."""

    filename: str
    line: int
    function: str

    def __str__(self) -> str:
        return f"{self.filename}:{self.line}, in {self.function}()"


class TranslationError(UnigpuError):
    """The kernel uses a Python construct that is not supported on GPUs.

    :param message: explanation of the problem.
    :param location: position in the source code, when known.
    """

    def __init__(self, message: str, location: Optional[SourceLocation] = None):
        self.message = message
        self.location = location
        super().__init__(f"[{location}] {message}" if location else message)

    def with_location(self, location: Optional[SourceLocation]) -> TranslationError:
        """Return the error completed with ``location`` (if it had none, and if
        ``location`` is known)."""
        if self.location is not None or location is None:
            return self
        return TranslationError(self.message, location)


class CompilationError(UnigpuError):
    """The driver's compiler (OpenCL, Metal) rejected the generated code.

    The generated code, with line numbers, is attached to the message to help diagnose.
    """

    def __init__(self, message: str, source: Optional[str] = None):
        self.source = source
        if source:
            numbered = "\n".join(f"{n:4d} | {line}"
                                 for n, line in enumerate(source.splitlines(), start=1))
            message = f"{message}\n\n--- generated code ---\n{numbered}"
        super().__init__(message)


class UnigpuPerformanceWarning(UserWarning):
    """Performance warning (equivalent of ``NumbaPerformanceWarning``)."""
