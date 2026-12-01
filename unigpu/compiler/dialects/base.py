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
        """Replace ``float64`` by ``float32`` for the Python floats if the language or the device
        does not have it."""
        if supports_float64 is not None:
            self.supports_float64 = supports_float64
        if default_float == T.FLOAT64 and not self.supports_float64:
            default_float = T.FLOAT32
        self.default_float = default_float

    # -- program structure --------------------------------------------------------------
    @abstractmethod
    def header(self, features: FrozenSet[str]) -> str:
        """Write the header of the program.

        :param features: what the program uses, among ``float64``, ``float16`` and ``warps``.
        :return: the header, with its last line feed.
        """

    @abstractmethod
    def kernel_signature(self, name: str, declarations: Sequence[str]) -> str:
        """Write the signature of the kernel.

        :param name: C name of the kernel.
        :param declarations: declarations of its parameters.
        :return: what precedes the brace of its body.
        """

    def device_signature(self, return_ctype: str, name: str,
                         declarations: Sequence[str]) -> str:
        """Write the signature of a device function.

        :param return_ctype: C type of the result.
        :param name: C name of the function.
        :param declarations: declarations of its parameters.
        :return: what precedes the brace of its body.
        """
        return f"{return_ctype} {name}({', '.join(declarations)})"

    def kernel_interface(self, params: Sequence[KernelParameter]) -> KernelInterface:
        """Lay out the parameters of a kernel (template method).

        :param params: the parameters, in order.
        :return: their declarations (followed by the geometry), their slots and the prologue of
            the kernel.
        """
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
        """Lay out a parameter of a kernel.

        :param param: the parameter.
        :param binding: its binding index.
        :return: its declaration, its local copy (``None`` if it needs none) and its slot.
        """
        declaration, copy = self._declare_parameter(param, binding)
        slot = DriverSlot(param.kind, binding, param.arg_index, param.dim,
                          self._transfer_dtype(param))
        return declaration, copy, slot

    @staticmethod
    def _transfer_dtype(param: KernelParameter):
        """Choose the NumPy type with which a driver passes a parameter.

        :param param: the parameter.
        :return: the type (``int32`` for a boolean), ``None`` for a memory.
        """
        if param.kind is SlotKind.SCALAR:
            ty = param.scalar_type
            return (T.INT32 if ty.is_bool else ty).np_dtype
        if param.kind in (SlotKind.SHAPE, SlotKind.DYNAMIC_SHARED_SIZE):
            return T.INT32.np_dtype
        return None

    @abstractmethod
    def _next_binding(self, kind: SlotKind, counters: Dict[str, int]) -> int:
        """Number the next parameter.

        :param kind: kind of the parameter.
        :param counters: number of parameters of each table, updated by this method.
        :return: binding index of the parameter.
        """

    @abstractmethod
    def _declare_parameter(self, param: KernelParameter,
                           binding: int) -> Tuple[str, Optional[str]]:
        """Declare a parameter of a kernel.

        :param param: the parameter.
        :param binding: its binding index.
        :return: its declaration, and its local copy for the prologue (``None`` if it needs
            none).
        """

    # -- miscellaneous -------------------------------------------------------------------
    @abstractmethod
    def printf(self, fmt: str, args: Sequence[str]) -> str:
        """Write a formatted printing.

        :param fmt: format, as a C string literal.
        :param args: C code of the values.
        :return: the call (without semicolon).
        :raises TranslationError: if the language has no such function.
        """

    def math_call(self, cname: str, args: Sequence[str]) -> str:
        """Write the call of a math function of the language's standard library.

        :param cname: C name of the function.
        :param args: C code of its arguments.
        :return: the call, or an equivalent expression.
        :raises TranslationError: if the language does not have the function.
        """
        return f"{cname}({', '.join(args)})"
