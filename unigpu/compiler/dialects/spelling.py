"""How a target language spells its types, its values and its declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from ...errors import TranslationError
from .. import types as T
from ..text import strip_parens
from .names import DYNAMIC_SHARED
from .scalars import c_literal, c_name


class TypeSpelling(ABC):
    """Types, literals, conversions and declarations of a C-like GPU language."""

    name = "?"
    supports_float64 = True

    @property
    @abstractmethod
    def qualifiers(self) -> Mapping[T.MemorySpace, str]:
        """Memory space qualifier of each :class:`~unigpu.compiler.types.MemorySpace`."""

    def ctype(self, ty: T.ScalarType) -> str:
        """C name of a scalar type.

        :raises TranslationError: for ``float64`` on a device without double precision.
        """
        if ty == T.FLOAT64 and not self.supports_float64:
            raise TranslationError(f"the {self.name} backend does not support float64 "
                                   "(double precision): use float32")
        return c_name(ty)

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

    def literal(self, value, ty: T.ScalarType) -> str:
        """C literal of value ``value`` and type ``ty``."""
        return c_literal(value, ty)

    def cast(self, code: str, ty: T.ScalarType) -> str:
        """Explicit C conversion: ``((type)(code))``."""
        return f"(({self.ctype(ty)})({strip_parens(code)}))"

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
