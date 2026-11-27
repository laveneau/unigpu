"""Common contract of the target languages (Strategy pattern).

The translator only knows :class:`Dialect`. Each target language (OpenCL C,
Metal Shading Language) provides its syntax by implementing the abstract
methods; everything they share (literals, index formulas, compare-and-swap
loops of the atomics...) is written only once, here.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ...errors import TranslationError
from ...lang.runtime import Geometry
from .. import types as T
from ..interface import (DriverSlot, KernelInterface, KernelParameter, ParameterLayout, ParamSlot,
                         SlotKind)
from ..text import strip_parens

_CTYPES: Mapping[str, str] = {
    "bool": "bool", "int8": "char", "int16": "short", "int32": "int", "int64": "long",
    "uint8": "uchar", "uint16": "ushort", "uint32": "uint", "uint64": "ulong",
    "float16": "half", "float32": "float", "float64": "double",
}

#: C name of the hidden variable used by ``syncthreads_count``.
SYNC_COUNTER = "_ug_sync_counter"
#: C names of the dynamic shared memory parameter and of its size.
DYNAMIC_SHARED = "_ug_dynamic_shared"
DYNAMIC_SHARED_BYTES = "_ug_dynamic_shared_bytes"
#: C name of the helper function of ``syncthreads_count``.
SYNC_COUNT_HELPER = "_ug_syncthreads_count"

#: Types supported by the atomics of the translated backends.
ATOMIC_TYPES = (T.INT32, T.UINT32, T.FLOAT32)

_AXES = "xyz"


class Dialect(ABC):
    """Syntax of a C-like GPU language.

    :param default_float: type of a Python float (``float64`` if supported).
    :param supports_float64: does the device accept ``double``?
    """

    name = "?"
    supports_float64 = True
    supports_printf = True
    #: Memory space qualifier of each :class:`~unigpu.compiler.types.MemorySpace`.
    qualifiers: ClassVar[Mapping[T.MemorySpace, str]] = {}
    #: Name of the native atomic function (32-bit integers) of each operation.
    native_atomics: ClassVar[Mapping[str, str]] = {}
    #: Type of a Python float.
    default_float: T.ScalarType

    def __init__(self, default_float: T.ScalarType = T.FLOAT32,
                 supports_float64: Optional[bool] = None):
        if supports_float64 is not None:
            self.supports_float64 = supports_float64
        if default_float == T.FLOAT64 and not self.supports_float64:
            default_float = T.FLOAT32
        self.default_float = default_float

    # -- types -------------------------------------------------------------------
    def ctype(self, ty: T.ScalarType) -> str:
        """C name of a scalar type.

        :raises TranslationError: for ``float64`` on a device without double precision.
        """
        if ty == T.FLOAT64 and not self.supports_float64:
            raise TranslationError(f"the {self.name} backend does not support float64 "
                                   "(double precision): use float32")
        return _CTYPES[ty.name]

    def storage_ctype(self, ty: T.ScalarType) -> str:
        """C name of the element type of an array."""
        return self.ctype(T.storage_type(ty))

    def qualified(self, space: T.MemorySpace, text: str) -> str:
        """Prefix ``text`` with the memory space qualifier (if there is one)."""
        qualifier = self.qualifiers[space]
        return f"{qualifier} {text}" if qualifier else text

    def pointer_type(self, aty: T.ArrayType) -> str:
        """C pointer type designating an array (function parameter)."""
        return self.qualified(aty.space, f"{self.storage_ctype(aty.dtype)}*")

    # -- literals and conversions -------------------------------------------------------
    def literal(self, value, ty: T.ScalarType) -> str:
        """C literal of value ``value`` and type ``ty``."""
        if ty.is_bool:
            return "true" if value else "false"
        if ty.is_float:
            return self._float_literal(float(value), ty)
        return self._int_literal(int(value), ty)

    def _float_literal(self, value: float, ty: T.ScalarType) -> str:
        if math.isnan(value):
            return "NAN"
        if math.isinf(value):
            return "INFINITY" if value > 0 else "(-INFINITY)"
        text = repr(value)  # always contains "." or "e" (e.g. 2.0, 1e-10)
        if ty == T.FLOAT32:
            text += "f"
        elif ty == T.FLOAT16:
            text = f"((half){text}f)"
        return f"({text})" if value < 0 else text

    def _int_literal(self, value: int, ty: T.ScalarType) -> str:
        if ty.is_unsigned:
            text = f"{value}u" if ty.bits <= 32 else f"{value}ul"
        elif ty.bits == 64:
            text = f"{value}L"
        else:
            text = str(value)
        if ty.bits < 32:
            text = f"(({self.ctype(ty)}){text})"
        return f"({text})" if value < 0 else text

    def cast(self, code: str, ty: T.ScalarType) -> str:
        """Explicit C conversion: ``((type)(code))``."""
        return f"(({self.ctype(ty)})({strip_parens(code)}))"

    # -- program structure --------------------------------------------------------------
    @abstractmethod
    def header(self, features: FrozenSet[str]) -> str:
        """Header of the program (``features`` ⊂ {'float64', 'float16'})."""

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
        declarations: List[str] = []
        slots: List[ParamSlot] = []
        prologue: List[str] = []
        for param in params:
            binding = self._next_binding(param.kind, counters)
            declaration, copy = self._declare_parameter(param, binding)
            declarations.append(declaration)
            if copy:
                prologue.append(copy)
            slots.append(DriverSlot(param.kind, binding, param.arg_index, param.dim,
                                   self._transfer_dtype(param)))
        declarations.extend(self.geometry_parameters())
        return ParameterLayout(tuple(declarations), tuple(slots), tuple(prologue))

    @staticmethod
    def _transfer_dtype(param: KernelParameter):
        if param.kind is SlotKind.SCALAR:
            ty = T.INT32 if param.ty.is_bool else param.ty
            return ty.np_dtype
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

    def geometry_parameters(self) -> List[str]:
        """Implicit kernel parameters giving the position of the thread."""
        return []

    def device_geometry_parameters(self) -> List[str]:
        """Hidden device function parameters giving the position of the thread."""
        return []

    def device_geometry_arguments(self) -> List[str]:
        """Arguments matching :meth:`device_geometry_parameters`."""
        return []

    # -- thread position ----------------------------------------------------------------
    @abstractmethod
    def geometry(self, kind: Geometry, axis: int) -> str:
        """C expression (``int``) of a component of ``threadIdx``, ``blockIdx``..."""

    def global_index(self, axis: int) -> str:
        """Global index ``blockIdx * blockDim + threadIdx`` along an axis."""
        return self._product_plus(Geometry.BLOCK_IDX, Geometry.BLOCK_DIM,
                                  Geometry.THREAD_IDX, axis)

    def global_size(self, axis: int) -> str:
        """Global size ``gridDim * blockDim`` along an axis."""
        g = self.geometry(Geometry.GRID_DIM, axis)
        b = self.geometry(Geometry.BLOCK_DIM, axis)
        return f"({g} * {b})"

    def _product_plus(self, a: Geometry, b: Geometry, c: Geometry, axis: int) -> str:
        return (f"({self.geometry(a, axis)} * {self.geometry(b, axis)}"
                f" + {self.geometry(c, axis)})")

    def linear_thread_index(self) -> str:
        """Linear index of the thread within its block (0 ... block size - 1)."""
        t = [self.geometry(Geometry.THREAD_IDX, k) for k in range(3)]
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"(({t[2]} * {d[1]} + {t[1]}) * {d[0]} + {t[0]})"

    def block_size(self) -> str:
        """Number of threads of the block."""
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"({d[0]} * {d[1]} * {d[2]})"

    @staticmethod
    def axis_name(axis: int) -> str:
        """Name ``x``, ``y`` or ``z`` of an axis."""
        return _AXES[axis]

    # -- synchronization ------------------------------------------------------------
    @abstractmethod
    def barrier(self) -> str:
        """C call of the block barrier (without semicolon)."""

    @abstractmethod
    def sync_counter_declaration(self) -> str:
        """Declaration (kernel scope) of the hidden counter of ``syncthreads_count``."""

    @abstractmethod
    def syncthreads_count_helper(self) -> str:
        """Code of the helper function :data:`SYNC_COUNT_HELPER`."""

    def syncthreads_count_call(self, predicate: str) -> str:
        """Call of :data:`SYNC_COUNT_HELPER`."""
        return (f"{SYNC_COUNT_HELPER}(&{SYNC_COUNTER}, {predicate}, "
                f"{self.linear_thread_index()})")

    # -- memory declarations ------------------------------------------------------------
    def shared_declaration(self, cty: str, name: str, size: int) -> str:
        """Declaration of an array in shared memory (kernel scope)."""
        return self.qualified(T.MemorySpace.SHARED, f"{cty} {name}[{size}];")

    def local_declaration(self, cty: str, name: str, size: int) -> str:
        """Declaration of an array private to the thread (default space of variables)."""
        return f"{cty} {name}[{size}];"

    def constant_declaration(self, cty: str, name: str, values: Sequence[str]) -> str:
        """Declaration (program scope) of an array in constant memory."""
        body = ", ".join(values) if values else "0"
        size = max(len(values), 1)
        return self.qualified(T.MemorySpace.CONSTANT, f"{cty} {name}[{size}] = {{{body}}};")

    def dynamic_shared_view(self, cty: str) -> str:
        """Typed pointer to the dynamic shared memory."""
        return f"(({self.qualified(T.MemorySpace.SHARED, cty)}*){DYNAMIC_SHARED})"

    # -- atomics --------------------------------------------------------------------
    def atomic_native(self, op: str, space: T.MemorySpace, ty: T.ScalarType,
                      address: str, value: str) -> Optional[str]:
        """Native atomic call, or ``None`` if the operation must be emulated."""
        function = self.native_atomics.get(op)
        if function is None or ty not in (T.INT32, T.UINT32):
            return None
        return self._native_atomic_call(function, space, ty, address, value)

    @abstractmethod
    def _native_atomic_call(self, function: str, space: T.MemorySpace, ty: T.ScalarType,
                            address: str, value: str) -> str:
        """Call of a native atomic function."""

    def atomic_update_helper(self, name: str, update: str, space: T.MemorySpace,
                             ty: T.ScalarType) -> str:
        """Helper function performing ``*p = update(old, v)`` with compare-and-swap.

        ``update`` is a C expression of ``old`` and ``v``.
        """
        cty = self.ctype(ty)
        return self._cas_loop(name, cty, space, f"({cty})({update})")

    @abstractmethod
    def _cas_loop(self, name: str, cty: str, space: T.MemorySpace, new_value: str) -> str:
        """32-bit compare-and-swap loop (code of the helper function)."""

    @abstractmethod
    def atomic_cas_helper(self, name: str, space: T.MemorySpace, ty: T.ScalarType) -> str:
        """Helper function ``name(p, expected, value)`` (semantics of ``atomicCAS``)."""

    # -- divers -----------------------------------------------------------------------
    @abstractmethod
    def printf(self, fmt: str, args: Sequence[str]) -> str:
        """C call of formatted printing (without semicolon)."""

    def math_call(self, cname: str, args: Sequence[str]) -> str:
        """Call of a math function of the language's standard library."""
        return f"{cname}({', '.join(args)})"
