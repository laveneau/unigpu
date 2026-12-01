"""Synchronization: ``syncthreads`` and ``syncthreads_count/and/or``."""

from __future__ import annotations

from typing import Callable

from ... import lang
from .. import types as T
from ..dialects.names import SYNC_COUNT_HELPER
from ..values import CExpression, Value, VoidCall
from .registry import CallSite, Intrinsic, IntrinsicRegistry


class Syncthreads(Intrinsic):
    """``syncthreads()`` → block barrier."""

    def lower(self, site: CallSite) -> Value:
        """Write the barrier of the dialect."""
        site.expect_arity(0)
        return VoidCall(site.ctx.dialect.barrier())


class SyncthreadsCount(Intrinsic):
    """``syncthreads_count/and/or(predicate)``: barrier + reduction of the predicate.

    Implemented with a hidden counter in shared memory, which makes it
    available on every translated backend.

    :param finish: formats the result from the code of the count.
    """

    def __init__(self, finish: Callable[[str, str], str]):
        """Keep what tells the three primitives apart."""
        self._finish = finish

    def lower(self, site: CallSite) -> Value:
        """Count the threads whose predicate is not 0, in the kernel itself only."""
        site.expect_arity(1)
        ctx = site.ctx
        ctx.require_kernel(f"{site.name}()", site.node)
        predicate = site.scalar(0)
        if not predicate.ty.is_int:
            raise site.error(lang.PREDICATE_MESSAGE.format(name=site.name))
        ctx.state.uses_sync_counter = True
        ctx.require_helper(SYNC_COUNT_HELPER, ctx.dialect.syncthreads_count_helper())
        count = ctx.dialect.syncthreads_count_call(f"({predicate.code} != 0)")
        return CExpression(self._finish(count, ctx.dialect.block_size()), T.INT32)


def register(registry: IntrinsicRegistry) -> None:
    """Register the synchronization primitives.

    :param registry: where they are registered.
    """
    registry.register(lang.syncthreads, Syncthreads())
    registry.register(lang.syncthreads_count, SyncthreadsCount(lambda count, size: count))
    registry.register(lang.syncthreads_and,
                      SyncthreadsCount(lambda count, size: f"((int)({count} == {size}))"))
    registry.register(lang.syncthreads_or,
                      SyncthreadsCount(lambda count, size: f"((int)({count} > 0))"))
