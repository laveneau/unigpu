"""Warps: ``syncwarp``, ``warpsize`` and ``laneid``.

They are refused, with an explanation, on the devices that have no warps.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Callable

from ... import lang
from .. import types as T
from ..dialects.warps import WarpSyntax
from ..values import CExpression, Value, VoidCall
from .registry import CallSite, Intrinsic, IntrinsicRegistry, ValueIntrinsic

if TYPE_CHECKING:  # pragma: no cover
    from ..context import FunctionContext


class Syncwarp(Intrinsic):
    """``syncwarp()`` → barrier of the warp."""

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(0)
        site.ctx.state.uses_warps = True
        return VoidCall(site.ctx.dialect.warps.barrier())


class WarpInteger(ValueIntrinsic):
    """``warpsize`` or ``laneid``: an integer of the thread.

    :param code: C code of the integer, in the syntax of the warps.
    """

    def __init__(self, code: Callable[[WarpSyntax], str]):
        self._code = code

    def lower_value(self, ctx: FunctionContext, node: ast.expr) -> Value:
        ctx.state.uses_warps = True
        return CExpression(self._code(ctx.dialect.warps), T.INT32)


def register(registry: IntrinsicRegistry) -> None:
    """Register the primitives of the warps."""
    registry.register(lang.syncwarp, Syncwarp())
    registry.register_value(lang.warpsize, WarpInteger(lambda warps: warps.size()))
    registry.register_value(lang.laneid, WarpInteger(lambda warps: warps.lane()))
