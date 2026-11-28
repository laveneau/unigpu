"""Atomic operations (unit: the call site, its context, its dialect, its atomic syntax, the
primitives of the language, the values, the types and the targets are mocked)."""

from types import SimpleNamespace

import pytest

from unigpu.compiler.dialects.atomics import AtomicTarget
from unigpu.compiler.intrinsics import atomics
from unigpu.compiler.intrinsics.atomics import (UPDATE_EXPRESSIONS, AtomicCompareAndSwap,
                                                AtomicOperation)
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.types import MemorySpace
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ...mocks import mock_of, patched
from ..value_doubles import (FLOAT32, FLOAT64, INT32, INT64, UINT32, array, array_type, built,
                             expression, patched_types)
from .site_doubles import site

V = expression("v", INT32)
INTEGERS = array("a", array_type(INT32))
FLOATS = array("s", array_type(FLOAT32, 1, MemorySpace.SHARED))


def element_address(address, aty):
    return mock_of(AtomicTarget, address=address, aty=aty)


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The values built, the types, the targets and the supported types are mocks."""
    built(monkeypatch, atomics, CExpression)
    patched_types(monkeypatch, atomics)
    monkeypatch.setattr(atomics, "ATOMIC_TYPES", (INT32, UINT32, FLOAT32))
    return patched(monkeypatch, atomics, "ElementAddress", side_effect=element_address)


def atomic(text, values):
    """Call site of ``text``, the element of its array being read as ``array[index]``."""
    call = site(text, values)
    call.expressions.element.side_effect = lambda array, index, node: expression(
        f"{array.ptr}[{index.id}]", array.dtype)
    call.ctx.dialect.atomics.native.return_value = None
    call.ctx.dialect.atomics.update_helper.side_effect = lambda name, update, aty: update
    call.ctx.dialect.atomics.cas_helper.side_effect = lambda name, aty: "cas"
    return call


def test_a_native_operation_is_used_when_the_dialect_has_one(collaborators):
    call = atomic("atomic.add(a, i, v)", (INTEGERS, None, V))
    call.ctx.dialect.atomics.native.return_value = "atomic_add(&a[i], v)"
    assert AtomicOperation("add").lower(call) == expression("atomic_add(&a[i], v)", INT32)
    collaborators.assert_called_once_with("&a[i]", INTEGERS.aty)
    op, target, value = call.ctx.dialect.atomics.native.call_args.args
    assert (op, target.address, target.aty, value) == ("add", "&a[i]", INTEGERS.aty, "v")
    call.expect_arity.assert_called_once_with(3)


def test_another_operation_is_emulated_by_a_helper():
    call = atomic("atomic.max(s, i, v)", (FLOATS, None, V))
    assert AtomicOperation("max").lower(call) == \
        expression("_ug_atomic_max_float32_shared(&s[i], float32(v))", FLOAT32)
    call.ctx.require_helper.assert_called_once_with("_ug_atomic_max_float32_shared",
                                                    UPDATE_EXPRESSIONS["max"])


def test_the_nan_operations_on_integers_are_the_plain_ones():
    call = atomic("atomic.nanmin(a, i, v)", (INTEGERS, None, V))
    AtomicOperation("nanmin").lower(call)
    assert call.ctx.dialect.atomics.native.call_args.args[0] == "min"


def test_the_bitwise_operations_only_apply_to_integers():
    with pytest.raises(TranslationError, match=r"atomic.and_\(\) only applies to integers"):
        AtomicOperation("and_").lower(atomic("atomic.and_(s, i, v)", (FLOATS, None, V)))


@pytest.mark.parametrize("target, message", [
    (V, r"the first argument of atomic.add\(\) must be an array"),
    (array("l", array_type(INT32, 1, MemorySpace.LOCAL)),
     "only arrays in global or shared memory accept atomic operations"),
    (array("d", array_type(FLOAT64)),
     r"not supported for float64 on this backend \(supported types: int32, uint32, float32\)"),
])
def test_the_target_is_a_writable_array_of_a_supported_type(target, message):
    with pytest.raises(TranslationError, match=message):
        AtomicOperation("add").lower(atomic("atomic.add(x, i, v)", (target, None, V)))


def test_a_compare_and_swap_calls_its_helper():
    call = atomic("atomic.cas(a, i, e, v)", (INTEGERS, None, expression("e", INT64), V))
    assert AtomicCompareAndSwap().lower(call) == \
        expression("_ug_atomic_cas_int32_global(&a[i], int32(e), v)", INT32)
    call.ctx.require_helper.assert_called_once_with("_ug_atomic_cas_int32_global", "cas")
    call.expect_arity.assert_called_once_with(4)


def test_the_atomic_operations_are_registered(monkeypatch):
    primitives = SimpleNamespace(**{op: f"atomic.{op}" for op in UPDATE_EXPRESSIONS},
                                 cas="atomic.cas")
    monkeypatch.setattr(atomics, "lang", SimpleNamespace(atomic=primitives))
    registry = mock_of(IntrinsicRegistry)
    atomics.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert registered["atomic.add"].op == "add"
    assert registered["atomic.and_"].op == "and_"
    assert isinstance(registered["atomic.cas"], AtomicCompareAndSwap)
    assert len(registered) == len(UPDATE_EXPRESSIONS) + 1
