"""Atomic operations: ``atomic.add``, ``sub``, ``and_``, ``or_``, ``xor``, ``exch``,
``inc``, ``dec``, ``max``, ``min``, ``nanmax``, ``nanmin`` and ``cas``.

32-bit integer operations have a native equivalent in OpenCL and in Metal;
the others (floats, CUDA-style ``inc``/``dec``) are emulated by a
compare-and-swap loop generated only once per type and memory space.
"""

from __future__ import annotations

from typing import Mapping

from ... import lang
from .. import types as T
from ..dialects.atomics import ATOMIC_TYPES, ElementAddress
from ..values import ArrayValue, CExpression, Value
from .registry import CallSite, Intrinsic, IntrinsicRegistry

#: New value as a function of the old one (``old``) and of the operand (``v``).
UPDATE_EXPRESSIONS: Mapping[str, str] = {
    "add": "old + v",
    "sub": "old - v",
    "and_": "old & v",
    "or_": "old | v",
    "xor": "old ^ v",
    "exch": "v",
    "inc": "(old >= v) ? 0 : (old + 1)",
    "dec": "((old == 0) || (old > v)) ? v : (old - 1)",
    "max": "(v > old) ? v : old",
    "min": "(v < old) ? v : old",
    "nanmax": "fmax(old, v)",
    "nanmin": "fmin(old, v)",
}
_INTEGER_ONLY = frozenset({"and_", "or_", "xor", "inc", "dec"})
_INTEGER_FALLBACK = {"nanmax": "max", "nanmin": "min"}
_WRITABLE_SPACES = (T.MemorySpace.GLOBAL, T.MemorySpace.SHARED)


def _target(site: CallSite) -> ArrayValue:
    array = site.value(0)
    if not isinstance(array, ArrayValue):
        raise site.error(f"the first argument of {site.name}() must be an array")
    if array.space not in _WRITABLE_SPACES:
        raise site.error(f"{site.name}(): only arrays in global or shared memory "
                         "accept atomic operations")
    dtype = array.dtype
    if dtype not in ATOMIC_TYPES:
        supported = ", ".join(str(t) for t in ATOMIC_TYPES)
        raise site.error(f"{site.name}() is not supported for {dtype} on this backend "
                         f"(supported types: {supported})")
    return array


def _address(site: CallSite, array: ArrayValue) -> str:
    element = site.expressions.element(array, site.args[1], site.node)
    return f"&{element.code}"


def _helper_name(op: str, array: ArrayValue) -> str:
    return f"_ug_atomic_{op.rstrip('_')}_{array.dtype}_{array.space.value}"


class AtomicOperation(Intrinsic):
    """``atomic.<op>(array, index, value)``; returns the old value."""

    def __init__(self, op: str):
        self.op = op

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(3)
        array = _target(site)
        op = self.op
        if op in _INTEGER_ONLY and not array.dtype.is_int:
            raise site.error(f"{site.name}() only applies to integers")
        if array.dtype.is_int:
            op = _INTEGER_FALLBACK.get(op, op)
        ctx, dialect = site.ctx, site.ctx.dialect
        address = _address(site, array)
        value = ctx.coerce(site.scalar(2), array.dtype)
        native = dialect.atomics.native(op, ElementAddress(address, array.aty), value)
        if native is not None:
            return CExpression(native, array.dtype)
        name = _helper_name(op, array)
        ctx.require_helper(name, dialect.atomics.update_helper(name, UPDATE_EXPRESSIONS[op],
                                                               array.aty))
        return CExpression(f"{name}({address}, {value})", array.dtype)


class AtomicCompareAndSwap(Intrinsic):
    """``atomic.cas(array, index, expected, value)``; returns the value read."""

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(4)
        array = _target(site)
        ctx = site.ctx
        address = _address(site, array)
        expected = ctx.coerce(site.scalar(2), array.dtype)
        value = ctx.coerce(site.scalar(3), array.dtype)
        name = _helper_name("cas", array)
        ctx.require_helper(name, ctx.dialect.atomics.cas_helper(name, array.aty))
        return CExpression(f"{name}({address}, {expected}, {value})", array.dtype)


def register(registry: IntrinsicRegistry) -> None:
    """Register the atomic operations."""
    for op in UPDATE_EXPRESSIONS:
        registry.register(getattr(lang.atomic, op), AtomicOperation(op))
    registry.register(lang.atomic.cas, AtomicCompareAndSwap())
