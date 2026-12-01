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
        """Find the C name of a scalar type.

        :param ty: the type.
        :return: its C name.
        :raises TranslationError: for ``float64`` on a device without double precision.
        """
        if ty == T.FLOAT64 and not self.supports_float64:
            raise TranslationError(f"the {self.name} backend does not support float64 "
                                   "(double precision): use float32")
        return c_name(ty)

    def storage_ctype(self, ty: T.ScalarType) -> str:
        """Find the C name of the elements of an array.

        :param ty: type of the elements for the kernel.
        :return: C name of the type that stores them.
        """
        return self.ctype(T.storage_type(ty))

    def qualified(self, space: T.MemorySpace, text: str) -> str:
        """Write the qualifier of a memory space before a text, if it has one.

        :param space: the memory space.
        :param text: type or declaration.
        :return: the text, with the qualifier.
        """
        qualifier = self.qualifiers[space]
        return f"{qualifier} {text}" if qualifier else text

    def pointer_type(self, aty: T.ArrayType) -> str:
        """Find the type of the pointer to an array (function parameter).

        :param aty: type of the array.
        :return: C type, with the qualifier of the memory space.
        """
        return self.qualified(aty.space, f"{self.storage_ctype(aty.dtype)}*")

    def literal(self, value, ty: T.ScalarType) -> str:
        """Write a literal.

        :param value: Python value.
        :param ty: type of the literal.
        :return: C code.
        """
        return c_literal(value, ty)

    def cast(self, code: str, ty: T.ScalarType) -> str:
        """Write an explicit conversion: ``((type)(code))``.

        :param code: C expression.
        :param ty: type of the result.
        :return: the converted expression, between parentheses.
        """
        return f"(({self.ctype(ty)})({strip_parens(code)}))"

    # -- memory declarations ------------------------------------------------------------
    def shared_declaration(self, cty: str, name: str, size: int) -> str:
        """Declare an array in shared memory (kernel scope).

        :param cty: C type of its elements.
        :param name: C name of the array.
        :param size: number of elements.
        :return: the declaration, with its semicolon.
        """
        return self.qualified(T.MemorySpace.SHARED, f"{cty} {name}[{size}];")

    def local_declaration(self, cty: str, name: str, size: int) -> str:
        """Declare an array private to the thread (default space of variables).

        :param cty: C type of its elements.
        :param name: C name of the array.
        :param size: number of elements.
        :return: the declaration, with its semicolon.
        """
        return f"{cty} {name}[{size}];"

    def constant_declaration(self, cty: str, name: str, values: Sequence[str]) -> str:
        """Declare an array in constant memory (program scope).

        :param cty: C type of its elements.
        :param name: C name of the array.
        :param values: literals of its elements; an empty array gets a zero.
        :return: the declaration, with its semicolon.
        """
        body = ", ".join(values) if values else "0"
        size = max(len(values), 1)
        return self.qualified(T.MemorySpace.CONSTANT, f"{cty} {name}[{size}] = {{{body}}};")

    def dynamic_shared_view(self, cty: str) -> str:
        """Write a typed pointer to the dynamic shared memory.

        :param cty: C type of its elements.
        :return: C expression.
        """
        return f"(({self.qualified(T.MemorySpace.SHARED, cty)}*){DYNAMIC_SHARED})"
