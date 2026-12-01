"""Atomic operations: ``atomic.add``, ``sub``, ``and_``, ``or_``, ``xor``, ``exch``,
``inc``, ``dec``, ``max``, ``min``, ``nanmax``, ``nanmin`` and ``cas``.

32-bit integer operations have a native equivalent in OpenCL and in Metal;
the others (floats, CUDA-style ``inc``/``dec``) are emulated by a
compare-and-swap loop generated only once per type and memory space.
"""

from __future__ import annotations

from typing import Mapping, Tuple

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
    """Find the array of an atomic operation (first argument).

    :param site: call of the operation.
    :return: the array.
    :raises TranslationError: if it is not an array, in a writable space, of a supported type.
    """
    array = site.value(0)
    if not isinstance(array, ArrayValue):
        raise site.error(f"the first argument of {site.name}() must be an array")
    if array.space not in _WRITABLE_SPACES:
        raise site.error(f"{site.name}(): only arrays in global or shared memory "
                         "accept atomic operations")
    _check_type(site, array.dtype)
    return array


def _check_type(site: CallSite, dtype: T.ScalarType) -> None:
    """Check the type of the elements.

    :param site: call of the operation.
    :param dtype: type of the elements.
    :raises TranslationError: if the atomics do not support ``dtype``.
    """
    if dtype not in ATOMIC_TYPES:
        supported = ", ".join(str(t) for t in ATOMIC_TYPES)
        raise site.error(f"{site.name}() is not supported for {dtype} on this backend "
                         f"(supported types: {supported})")


def _address(site: CallSite, array: ArrayValue) -> str:
    """Write the address of the element (second argument: its index).

    :param site: call of the operation.
    :param array: the array.
    :return: C expression.
    """
    element = site.expressions.element(array, site.args[1], site.node)
    return f"&{element.code}"


def _helper_name(op: str, aty: T.ArrayType) -> str:
    """Name the helper function of an operation: one per type and memory space.

    :param op: name of the operation.
    :param aty: type of the array.
    :return: C name.
    """
    return f"_ug_atomic_{op.rstrip('_')}_{aty.dtype}_{aty.space.value}"


class AtomicOperation(Intrinsic):
    """``atomic.<op>(array, index, value)``; returns the old value.

    :param op: name of the operation in ``unigpu.atomic``.
    """

    def __init__(self, op: str):
        """Keep the name of the operation."""
        self.op = op

    def lower(self, site: CallSite) -> Value:
        """Use the native function of the language, or otherwise emulate it."""
        site.expect_arity(3)
        array = _target(site)
        op = self._operation(site, array.dtype)
        target = ElementAddress(_address(site, array), array.aty)
        value = site.ctx.coerce(site.scalar(2), array.dtype)
        native = site.ctx.dialect.atomics.native(op, target, value)
        if native is not None:
            return CExpression(native, array.dtype)
        return self._emulated(site, op, (target, value))

    def _operation(self, site: CallSite, dtype: T.ScalarType) -> str:
        """Choose the operation to perform: for integers, ``nanmax`` is ``max`` and ``nanmin`` is
        ``min``.

        :param site: call of the operation.
        :param dtype: type of the elements.
        :return: name of the operation.
        :raises TranslationError: for an integer operation on floats.
        """
        if self.op in _INTEGER_ONLY and not dtype.is_int:
            raise site.error(f"{site.name}() only applies to integers")
        return _INTEGER_FALLBACK.get(self.op, self.op) if dtype.is_int else self.op

    @staticmethod
    def _emulated(site: CallSite, op: str, operands: Tuple[ElementAddress, str]) -> Value:
        """Write the call of the helper function emulating an operation with compare-and-swap.

        :param site: call of the operation.
        :param op: name of the operation.
        :param operands: element to modify, and C code of the operand.
        :return: the old value.
        """
        target, value = operands
        name = _helper_name(op, target.aty)
        site.ctx.require_helper(name, site.ctx.dialect.atomics.update_helper(
            name, UPDATE_EXPRESSIONS[op], target.aty))
        return CExpression(f"{name}({target.address}, {value})", target.aty.dtype)


class AtomicCompareAndSwap(Intrinsic):
    """``atomic.cas(array, index, expected, value)``; returns the value read."""

    def lower(self, site: CallSite) -> Value:
        """Always use a helper function, even if the language has a native one."""
        site.expect_arity(4)
        array = _target(site)
        ctx = site.ctx
        address = _address(site, array)
        expected = ctx.coerce(site.scalar(2), array.dtype)
        value = ctx.coerce(site.scalar(3), array.dtype)
        name = _helper_name("cas", array.aty)
        ctx.require_helper(name, ctx.dialect.atomics.cas_helper(name, array.aty))
        return CExpression(f"{name}({address}, {expected}, {value})", array.dtype)


def register(registry: IntrinsicRegistry) -> None:
    """Register the atomic operations.

    :param registry: where they are registered.
    """
    for op in UPDATE_EXPRESSIONS:
        registry.register(getattr(lang.atomic, op), AtomicOperation(op))
    registry.register(lang.atomic.cas, AtomicCompareAndSwap())
