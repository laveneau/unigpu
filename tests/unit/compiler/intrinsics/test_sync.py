"""Synchronizations (unit: the call site, its context, its dialect, the values and the types
are mocked)."""

import pytest

from unigpu import lang
from unigpu.compiler.intrinsics import sync
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.intrinsics.sync import Syncthreads, SyncthreadsCount
from unigpu.compiler.values import CExpression, VoidCall
from unigpu.errors import TranslationError

from ...mocks import mock_of
from ..value_doubles import BOOL, FLOAT32, INT32, built, expression, patched_types
from .site_doubles import site

P = expression("p", INT32)


@pytest.fixture(autouse=True)
def values(monkeypatch):
    """The values built and the types are mocks."""
    patched_types(monkeypatch, sync)
    return built(monkeypatch, sync, CExpression, VoidCall)


def test_syncthreads_is_a_barrier(values):
    call = site("syncthreads()")
    call.ctx.dialect.barrier.return_value = "barrier()"
    assert Syncthreads().lower(call).code == "barrier()"
    values[1].assert_called_once_with("barrier()")
    call.expect_arity.assert_called_once_with(0)


def counted(predicate, finish=lambda count, size: f"{count}/{size}"):
    call = site("syncthreads_count(p)", (predicate,))
    call.ctx.dialect.syncthreads_count_helper.return_value = "helper"
    call.ctx.dialect.syncthreads_count_call.side_effect = lambda code: f"count{code}"
    call.ctx.dialect.block_size.return_value = "size"
    return call, SyncthreadsCount(finish).lower(call)


def test_a_counting_barrier_reduces_its_predicate():
    call, value = counted(P)
    assert value == expression("count(p != 0)/size", INT32)
    call.ctx.require_kernel.assert_called_once_with("syncthreads_count()", call.node)
    call.ctx.require_helper.assert_called_once_with("_ug_syncthreads_count", "helper")
    assert call.ctx.state.uses_sync_counter is True


@pytest.mark.parametrize("ty", [BOOL, FLOAT32])
def test_the_predicate_is_an_integer(ty):
    with pytest.raises(TranslationError, match=r"write syncthreads_count\(int\(condition\)\)"):
        counted(expression("p", ty))


@pytest.mark.parametrize("stub, code", [
    (lang.syncthreads_count, "c"), (lang.syncthreads_and, "((int)(c == n))"),
    (lang.syncthreads_or, "((int)(c > 0))"),
])
def test_the_synchronizations_are_registered(stub, code):
    registry = mock_of(IntrinsicRegistry)
    sync.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert isinstance(registered[lang.syncthreads], Syncthreads)
    call = site("syncthreads_count(p)", (P,))
    call.ctx.dialect.syncthreads_count_call.return_value = "c"
    call.ctx.dialect.block_size.return_value = "n"
    assert registered[stub].lower(call).code == code
