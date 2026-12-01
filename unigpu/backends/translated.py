"""Foundation of the backends that translate Python to C (OpenCL, Metal).

:class:`TranslatingDriver` fixes the launch algorithm (template method):
get the compiled program of the kernel from its :class:`KernelTranslation`,
bind the arguments according to the ABI, then delegate the compilation and
the submission to the sub-backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Set

import numpy as np

from ..compiler.interface import ParamSlot, SlotKind, TranslatedProgram
from ..core.driver import Driver, KernelSpec
from ..core.families import BufferT, EventT, StreamT
from ..core.launch import LaunchConfig
from ..core.options import JitOptions
from .translation import CompiledProgram, KernelTranslation

if TYPE_CHECKING:  # pragma: no cover
    from ..core.device import Device


class BoundArgument(ABC):
    """Value to pass for a parameter of the kernel.

    ``value`` is a :class:`Buffer` (``BUFFER``), a number of bytes
    (``DYNAMIC_SHARED``) or a NumPy scalar (other cases).
    """

    slot: ParamSlot
    value: Any


@dataclass(frozen=True)
class SlotValue(BoundArgument):
    """Value bound to a slot of the ABI."""

    slot: ParamSlot
    value: Any


#: Value of a slot, read from the arguments of the launch and its dynamic shared memory.
_SLOT_VALUES: Dict[SlotKind, Callable[[ParamSlot, Sequence[Any], int], Any]] = {
    SlotKind.BUFFER: lambda slot, args, sharedmem: args[slot.arg_index].buffer,
    SlotKind.SHAPE: lambda slot, args, sharedmem: np.int32(args[slot.arg_index].shape[slot.dim]),
    SlotKind.SCALAR: lambda slot, args, sharedmem: np.array(
        args[slot.arg_index]).astype(slot.dtype)[()],
    SlotKind.DYNAMIC_SHARED: lambda slot, args, sharedmem: sharedmem,
    SlotKind.DYNAMIC_SHARED_SIZE: lambda slot, args, sharedmem: np.int32(sharedmem),
}


def bind_arguments(slots: Sequence[ParamSlot], args: Sequence[Any],
                   sharedmem: int) -> List[BoundArgument]:
    """Find the value of each slot of the ABI.

    :param slots: slots of the translated kernel.
    :param args: arguments of the launch, ready for the driver.
    :param sharedmem: bytes of dynamic shared memory per block.
    :return: value of each slot, in the same order.
    """
    return [SlotValue(slot, _SLOT_VALUES[slot.kind](slot, args, sharedmem)) for slot in slots]


class KernelLaunch(ABC):
    """What a translated backend submits: the compiled program, its configuration
    and the values of its slots."""

    compiled: CompiledProgram
    config: LaunchConfig
    arguments: List[BoundArgument]


@dataclass(frozen=True)
class BoundLaunch(KernelLaunch):
    """Launch whose arguments are bound to the slots of its program."""

    compiled: CompiledProgram
    config: LaunchConfig
    arguments: List[BoundArgument]


class TranslatingDriver(Driver[BufferT, StreamT, EventT]):
    """Driver of a translated backend; subclasses provide compilation and submission.

    :param device: device of the driver.
    :param translation: programs of the kernels, in the dialect of the device.
    """

    def __init__(self, device: Device[Any], translation: KernelTranslation):
        """Start without any stream to wait for; the subclass then creates the default one."""
        super().__init__(device)
        self._translation = translation
        self._busy: Set[StreamT] = set()

    # -- template method of the launch ------------------------------------------------------
    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        """Get the compiled program, order the streams, bind the arguments, then submit the kernel.
        """
        stream = self.resolve_stream(config.stream)
        compiled = self._translation.compiled(
            kernel, args, lambda program: self._build(program, kernel.options))
        self.order_with_default_stream(stream)
        arguments = bind_arguments(compiled.program.slots, args, config.sharedmem)
        self._enqueue(BoundLaunch(compiled, config, arguments), stream)

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Give the translated source, which the driver does not compile."""
        return self._translation.source(kernel, args)

    @abstractmethod
    def _build(self, program: TranslatedProgram, options: JitOptions) -> Any:
        """Compile a program with the compiler of the driver.

        :param program: translated program.
        :param options: options of the kernel.
        :return: what the backend needs to launch the kernel.
        :raises CompilationError: if the driver rejects the code.
        """

    @abstractmethod
    def _enqueue(self, launch: KernelLaunch, stream: StreamT) -> None:
        """Submit a kernel, without waiting for its end.

        :param launch: compiled program, configuration and arguments.
        :param stream: stream of the launch.
        :raises LaunchError: if the launch exceeds the limits of the compiled kernel.
        """

    # -- semantics of the default stream (CUDA's "legacy default stream") ---------------------
    def order_with_default_stream(self, stream: StreamT) -> None:
        """Order the streams as CUDA does: the default stream waits for the other streams, and the
        other streams wait for the default stream. The other streams are kept until waited for,
        even if the user drops them.

        :param stream: stream that will be given commands.
        """
        if stream is self.default_stream:
            self._wait_for_busy_streams()
        else:
            self.default_stream.synchronize()
            self._busy.add(stream)

    def _wait_for_busy_streams(self) -> None:
        """Wait for the streams given commands; a stream that fails leaves the others."""
        while self._busy:
            self._busy.pop().synchronize()

    def synchronize(self) -> None:
        """Wait for the other streams that were given commands, then for the default one."""
        self._wait_for_busy_streams()
        self.default_stream.synchronize()
