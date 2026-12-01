"""Primitives recognized by the translator.

:func:`default_registry` builds the complete registry; each module
(``indexing``, ``sync``, ``warps``, ``memory``, ``atomics``, ``mathlib``, ``builtins``)
registers its own translators.
"""

from functools import cache

from . import atomics, builtins, indexing, mathlib, memory, sync, warps
from .registry import (AttributeIntrinsic, CallSite, Intrinsic, IntrinsicRegistry,
                       IntrinsicTable, ValueIntrinsic)

_MODULES = (indexing, sync, warps, memory, atomics, mathlib, builtins)


@cache
def default_registry() -> IntrinsicRegistry:
    """Build the registry of all the primitives.

    :return: the same registry at each call.
    """
    registry = IntrinsicTable()
    for module in _MODULES:
        module.register(registry)
    return registry


__all__ = ["AttributeIntrinsic", "CallSite", "Intrinsic", "IntrinsicRegistry",
           "ValueIntrinsic", "default_registry"]
