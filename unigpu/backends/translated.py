"""Foundation of the backends that translate Python to C (OpenCL, Metal).

:class:`TranslatingDriver` fixes the launch algorithm (template method):
determine the types, translate and compile once (cache), bind the arguments
according to the ABI, then delegate the submission to the sub-backend.
"""

from __future__ import annotations

import weakref
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Sequence

import numpy as np

from ..compiler import translate
from ..compiler.dialects.base import Dialect
from ..compiler.interface import ParamSlot, SlotKind, TranslatedProgram
from ..core.cache import WeakCompilationCache
from ..core.driver import Driver, KernelSpec
from ..core.families import BufferT, EventT, StreamT
from ..core.launch import LaunchConfig
from ..core.options import JitOptions

if TYPE_CHECKING:  # pragma: no cover
    from ..core.device import Device


@dataclass(frozen=True)
class BoundArgument:
    """Value to pass for a parameter of the kernel.

    ``value`` is a :class:`Buffer` (``BUFFER``), a number of bytes
    (``DYNAMIC_SHARED``) or a NumPy scalar (other cases).
    """

    slot: ParamSlot
    value: Any


def bind_arguments(slots: Sequence[ParamSlot], args: Sequence[Any],
                   sharedmem: int) -> List[BoundArgument]:
    """Associate with each slot of the ABI the value taken from the launch's arguments."""
    bound = []
    for slot in slots:
        kind = slot.kind
        if kind is SlotKind.BUFFER:
            value: Any = args[slot.arg_index].buffer
        elif kind is SlotKind.SHAPE:
            value = np.int32(args[slot.arg_index].shape[slot.dim])
        elif kind is SlotKind.SCALAR:
            value = np.array(args[slot.arg_index]).astype(slot.dtype)[()]
        elif kind is SlotKind.DYNAMIC_SHARED:
            value = sharedmem
        else:  # SlotKind.DYNAMIC_SHARED_SIZE
            value = np.int32(sharedmem)
        bound.append(BoundArgument(slot, value))
    return bound


@dataclass(frozen=True)
class CompiledProgram:
    """Program translated and compiled by the driver (``handle`` depends on the backend)."""

    program: TranslatedProgram
    handle: Any


class TranslatingDriver(Driver[BufferT, StreamT, EventT]):
    """Driver of a translated backend; subclasses provide compilation and submission."""

    #: Dialect (set by the subclass according to the device's capabilities).
    dialect: Dialect

    def __init__(self, device: Device[Any]):
        super().__init__(device)
        self._programs = WeakCompilationCache()
        self._streams: weakref.WeakSet[StreamT] = weakref.WeakSet()

    # -- template method of the launch ------------------------------------------------------
    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        stream = self.resolve_stream(config.stream)
        argtypes = kernel.argument_types(args, self.dialect.default_float)
        compiled = self._programs.get_or_compile(
            kernel, argtypes, lambda: self._compile(kernel, argtypes))
        self.order_with_default_stream(stream)
        self._enqueue(compiled, config, stream,
                      bind_arguments(compiled.program.slots, args, config.sharedmem))

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        argtypes = kernel.argument_types(args, self.dialect.default_float)
        return translate(kernel.py_func, argtypes, self.dialect).source

    def _compile(self, kernel: KernelSpec, argtypes) -> CompiledProgram:
        program = translate(kernel.py_func, argtypes, self.dialect)
        return CompiledProgram(program, self._build(program, kernel.options))

    @abstractmethod
    def _build(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """Compile the source with the driver's compiler.

        :raises CompilationError: if the driver rejects the code.
        """

    @abstractmethod
    def _enqueue(self, compiled: CompiledProgram, config: LaunchConfig, stream: StreamT,
                 arguments: List[BoundArgument]) -> None:
        """Submit the kernel to ``stream``."""

    # -- semantics of the default stream (CUDA's "legacy default stream") ---------------------
    def register_stream(self, stream: StreamT) -> StreamT:
        """Remember a stream created by the user."""
        self._streams.add(stream)
        return stream

    def order_with_default_stream(self, stream: StreamT) -> None:
        """Order the streams as CUDA does: the default stream waits for the other
        streams, and the other streams wait for the default stream."""
        if stream is self.default_stream:
            for other in list(self._streams):
                other.synchronize()
        else:
            self.default_stream.synchronize()

    def synchronize(self) -> None:
        for other in list(self._streams):
            other.synchronize()
        self.default_stream.synchronize()

