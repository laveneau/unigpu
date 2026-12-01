"""Atomic operations of the target languages: native calls and compare-and-swap helpers.

32-bit integer operations have a native equivalent in OpenCL and in Metal;
the others are emulated by a compare-and-swap loop, whose code each language
gives (:class:`CasAtomics`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Optional

from .. import types as T
from .scalars import c_name

#: Types supported by the atomics of the translated backends.
ATOMIC_TYPES = (T.INT32, T.UINT32, T.FLOAT32)


class AtomicTarget(ABC):
    """Element of an array on which an atomic operation applies."""

    #: C expression of the address of the element
    address: str
    #: type of the array (type of its elements and memory space)
    aty: T.ArrayType


@dataclass(frozen=True)
class ElementAddress(AtomicTarget):
    """Address of an element and type of its array."""

    address: str
    aty: T.ArrayType


class AtomicSyntax(ABC):
    """Atomic operations of a target language."""

    @abstractmethod
    def native(self, op: str, target: AtomicTarget, value: str) -> Optional[str]:
        """Write an atomic operation with a function of the language.

        :param op: name of the operation (``add``, ``max``...).
        :param target: element to modify.
        :param value: C code of the operand.
        :return: the call, or ``None`` if the operation must be emulated.
        """

    @abstractmethod
    def update_helper(self, name: str, update: str, aty: T.ArrayType) -> str:
        """Write a helper function performing ``*p = update(old, v)`` with compare-and-swap.

        :param name: C name of the helper function.
        :param update: C expression of ``old`` and ``v``.
        :param aty: type of the array to which the element belongs.
        :return: code of the helper function, which gives the old value.
        """

    @abstractmethod
    def cas_helper(self, name: str, aty: T.ArrayType) -> str:
        """Write a helper function ``name(p, expected, value)`` (semantics of ``atomicCAS``).

        :param name: C name of the helper function.
        :param aty: type of the array to which the element belongs.
        :return: code of the helper function, which gives the old value.
        """


class CasAtomics(AtomicSyntax):
    """Native functions for 32-bit integers, compare-and-swap loops for the rest.

    :param functions: name of the native function of each operation.
    :param qualifiers: memory space qualifier of each memory space.
    """

    def __init__(self, functions: Mapping[str, str],
                 qualifiers: Mapping[T.MemorySpace, str]):
        """Keep what depends on the language."""
        self._functions = functions
        self._qualifiers = qualifiers

    def native(self, op: str, target: AtomicTarget, value: str) -> Optional[str]:
        """Use the function of the operation, if there is one, for ``int32`` and ``uint32``."""
        function = self._functions.get(op)
        if function is None or target.aty.dtype not in (T.INT32, T.UINT32):
            return None
        return self._native_call(function, target, value)

    def update_helper(self, name: str, update: str, aty: T.ArrayType) -> str:
        """Convert the new value to the type of the elements, for the compare-and-swap loop."""
        return self._cas_loop(name, aty, f"({c_name(aty.dtype)})({update})")

    def _qualifier(self, aty: T.ArrayType) -> str:
        """Find the qualifier of the pointers to an array.

        :param aty: type of the array.
        :return: qualifier of its memory space.
        """
        return self._qualifiers[aty.space]

    @abstractmethod
    def _native_call(self, function: str, target: AtomicTarget, value: str) -> str:
        """Write the call of a native atomic function.

        :param function: name of the function.
        :param target: element to modify.
        :param value: C code of the operand.
        :return: the call, which gives the old value.
        """

    @abstractmethod
    def _cas_loop(self, name: str, aty: T.ArrayType, new_value: str) -> str:
        """Write a helper function with a compare-and-swap loop on 32 bits.

        :param name: C name of the helper function.
        :param aty: type of the array to which the element belongs.
        :param new_value: C code of the value to store.
        :return: code of the helper function.
        """
