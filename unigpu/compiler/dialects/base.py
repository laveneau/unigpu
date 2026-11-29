"""Common contract of the target languages (Strategy pattern).

The translator only knows :class:`Dialect`. Each target language (OpenCL C,
Metal Shading Language) provides its syntax by implementing the abstract
methods; everything they share (literals, index formulas, kernel parameters...)
is written only once: here, in :class:`~.spelling.TypeSpelling` and in
:class:`~.threads.ThreadSyntax`.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar, Dict, FrozenSet, Optional, Sequence, Tuple

from .. import types as T
from ..interface import (DriverSlot, KernelInterface, KernelParameter, ParameterLayout, ParamSlot,
                         SlotKind)
from .atomics import AtomicSyntax
from .spelling import TypeSpelling
from .threads import ThreadSyntax
from .warps import WarpSyntax


class Dialect(TypeSpelling, ThreadSyntax):
    """Syntax of a C-like GPU language.

    :param default_float: type of a Python float (``float64`` if supported).
    :param supports_float64: does the device accept ``double``?
    """

    supports_printf = True
    #: Atomic operations of the language.
    atomics: ClassVar[AtomicSyntax]
    #: Warps of the language, or of the device.
    warps: WarpSyntax
    #: Type of a Python float.
    default_float: T.ScalarType

    def __init__(self, default_float: T.ScalarType = T.FLOAT32,
                 supports_float64: Optional[bool] = None):
        if supports_float64 is not None:
            self.supports_float64 = supports_float64
        if default_float == T.FLOAT64 and not self.supports_float64:
            default_float = T.FLOAT32
        self.default_float = default_float

    # -- program structure --------------------------------------------------------------
    @abstractmethod
    def header(self, features: FrozenSet[str]) -> str:
        """Header of the program (``features`` ⊂ {'float64', 'float16',
        'warps'})."""

    @abstractmethod
    def kernel_signature(self, name: str, declarations: Sequence[str]) -> str:
        """C signature of the kernel, from the parameter declarations."""

    def device_signature(self, return_ctype: str, name: str,
                         declarations: Sequence[str]) -> str:
        """C signature of a device function."""
        return f"{return_ctype} {name}({', '.join(declarations)})"

    def kernel_interface(self, params: Sequence[KernelParameter]) -> KernelInterface:
        """Declarations, slots and prologue of a kernel's parameters (template method)."""
        counters: Dict[str, int] = {}
        entries = [self._parameter_entry(param, self._next_binding(param.kind, counters))
                   for param in params]
        declarations = [declaration for declaration, _, _ in entries]
        prologue = [copy for _, copy, _ in entries if copy]
        slots = [slot for _, _, slot in entries]
        return ParameterLayout((*declarations, *self.geometry_parameters()), tuple(slots),
                               tuple(prologue))

    def _parameter_entry(self, param: KernelParameter,
                         binding: int) -> Tuple[str, Optional[str], ParamSlot]:
        """Declaration, possible local copy and slot of a kernel parameter."""
        declaration, copy = self._declare_parameter(param, binding)
        slot = DriverSlot(param.kind, binding, param.arg_index, param.dim,
                          self._transfer_dtype(param))
        return declaration, copy, slot

    @staticmethod
    def _transfer_dtype(param: KernelParameter):
        if param.kind is SlotKind.SCALAR:
            ty = param.scalar_type
            return (T.INT32 if ty.is_bool else ty).np_dtype
        if param.kind in (SlotKind.SHAPE, SlotKind.DYNAMIC_SHARED_SIZE):
            return T.INT32.np_dtype
        return None

    @abstractmethod
    def _next_binding(self, kind: SlotKind, counters: Dict[str, int]) -> int:
        """Binding index of the next parameter of kind ``kind``."""

    @abstractmethod
    def _declare_parameter(self, param: KernelParameter,
                           binding: int) -> Tuple[str, Optional[str]]:
        """C declaration of the parameter and possible local copy (prologue)."""

    # -- miscellaneous -------------------------------------------------------------------
    @abstractmethod
    def printf(self, fmt: str, args: Sequence[str]) -> str:
        """C call of formatted printing (without semicolon)."""

    def math_call(self, cname: str, args: Sequence[str]) -> str:
        """Call of a math function of the language's standard library."""
        return f"{cname}({', '.join(args)})"
