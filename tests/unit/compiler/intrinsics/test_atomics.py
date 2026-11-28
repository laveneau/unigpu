"""Atomic operations (unit: the call site, its context, its dialect and its atomic
syntax are mocked)."""

import pytest

from unigpu import lang
from unigpu.compiler import types as T
from unigpu.compiler.dialects.atomics import ElementAddress
from unigpu.compiler.intrinsics import atomics
from unigpu.compiler.intrinsics.atomics import (UPDATE_EXPRESSIONS, AtomicCompareAndSwap,
                                                AtomicOperation)
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.values import CExpression, PointerArray
from unigpu.errors import TranslationError

from ...mocks import mock_of
from .site_doubles import site

V = CExpression("v", T.INT32)
INTEGERS = PointerArray("a", T.ContiguousArrayType(T.INT32, 1))
FLOATS = PointerArray("s", T.ContiguousArrayType(T.FLOAT32, 1, T.MemorySpace.SHARED))


def atomic(text, values):
    """Call site of ``text``, the element of its array being read as ``array[index]``."""
    call = site(text, values)
    call.expressions.element.side_effect = lambda array, index, node: CExpression(
        f"{array.ptr}[{index.id}]", array.dtype)
    call.ctx.dialect.atomics.native.return_value = None
    call.ctx.dialect.atomics.update_helper.side_effect = lambda name, update, aty: update
    call.ctx.dialect.atomics.cas_helper.side_effect = lambda name, aty: "cas"
    return call


def test_a_native_operation_is_used_when_the_dialect_has_one():
    call = atomic("atomic.add(a, i, v)", (INTEGERS, None, V))
    call.ctx.dialect.atomics.native.return_value = "atomic_add(&a[i], v)"
    assert AtomicOperation("add").lower(call) == CExpression("atomic_add(&a[i], v)", T.INT32)
    call.ctx.dialect.atomics.native.assert_called_once_with(
        "add", ElementAddress("&a[i]", INTEGERS.aty), "v")
    call.expect_arity.assert_called_once_with(3)


def test_another_operation_is_emulated_by_a_helper():
    call = atomic("atomic.max(s, i, v)", (FLOATS, None, V))
    assert AtomicOperation("max").lower(call) == \
        CExpression("_ug_atomic_max_float32_shared(&s[i], float32(v))", T.FLOAT32)
    call.ctx.require_helper.assert_called_once_with("_ug_atomic_max_float32_shared",
                                                    UPDATE_EXPRESSIONS["max"])


def test_the_nan_operations_on_integers_are_the_plain_ones():
    call = atomic("atomic.nanmin(a, i, v)", (INTEGERS, None, V))
    AtomicOperation("nanmin").lower(call)
    assert call.ctx.dialect.atomics.native.call_args.args[0] == "min"


def test_the_bitwise_operations_only_apply_to_integers():
    with pytest.raises(TranslationError, match=r"atomic.and_\(\) only applies to integers"):
        AtomicOperation("and_").lower(atomic("atomic.and_(s, i, v)", (FLOATS, None, V)))


@pytest.mark.parametrize("array, message", [
    (V, r"the first argument of atomic.add\(\) must be an array"),
    (PointerArray("l", T.ContiguousArrayType(T.INT32, 1, T.MemorySpace.LOCAL)),
     "only arrays in global or shared memory accept atomic operations"),
    (PointerArray("d", T.ContiguousArrayType(T.FLOAT64, 1)),
     r"not supported for float64 on this backend \(supported types: int32, uint32, float32\)"),
])
def test_the_target_is_a_writable_array_of_a_supported_type(array, message):
    with pytest.raises(TranslationError, match=message):
        AtomicOperation("add").lower(atomic("atomic.add(x, i, v)", (array, None, V)))


def test_a_compare_and_swap_calls_its_helper():
    call = atomic("atomic.cas(a, i, e, v)", (INTEGERS, None, CExpression("e", T.INT64), V))
    assert AtomicCompareAndSwap().lower(call) == \
        CExpression("_ug_atomic_cas_int32_global(&a[i], int32(e), v)", T.INT32)
    call.ctx.require_helper.assert_called_once_with("_ug_atomic_cas_int32_global", "cas")
    call.expect_arity.assert_called_once_with(4)


def test_the_atomic_operations_are_registered():
    registry = mock_of(IntrinsicRegistry)
    atomics.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert registered[lang.atomic.add].op == "add"
    assert registered[lang.atomic.and_].op == "and_"
    assert isinstance(registered[lang.atomic.cas], AtomicCompareAndSwap)
    assert len(registered) == len(UPDATE_EXPRESSIONS) + 1
