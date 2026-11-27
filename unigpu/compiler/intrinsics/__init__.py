"""Primitives recognized by the translator.

:func:`default_registry` builds the complete registry; each module
(``indexing``, ``sync``, ``memory``, ``atomics``, ``mathlib``, ``builtins``)
registers its own translators.
"""

from functools import cache

from . import atomics, builtins, indexing, mathlib, memory, sync
from .registry import AttributeIntrinsic, CallSite, Intrinsic, IntrinsicRegistry, IntrinsicTable

_MODULES = (indexing, sync, memory, atomics, mathlib, builtins)


@cache
def default_registry() -> IntrinsicRegistry:
    """Registry holding every primitive of the common core."""
    registry = IntrinsicTable()
    for module in _MODULES:
        module.register(registry)
    return registry


__all__ = ["AttributeIntrinsic", "CallSite", "Intrinsic", "IntrinsicRegistry",
           "default_registry"]
