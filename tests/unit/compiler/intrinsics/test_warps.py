"""Warps (unit: the call site, its context, its dialect, the values and the types are
mocked)."""

import ast

import pytest

from unigpu import lang
from unigpu.compiler.intrinsics import warps
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.intrinsics.warps import Syncwarp, WarpInteger
from unigpu.compiler.values import CExpression, VoidCall

from ...mocks import mock_of
from ..value_doubles import INT32, built, expression, patched_types
from .site_doubles import context, site

NODE = ast.Name("laneid")


@pytest.fixture(autouse=True)
def values(monkeypatch):
    """The values built and the types are mocks."""
    patched_types(monkeypatch, warps)
    return built(monkeypatch, warps, CExpression, VoidCall)


def test_syncwarp_is_the_barrier_of_the_warp():
    call = site("syncwarp()")
    call.ctx.dialect.warps.barrier.return_value = "warp_barrier()"
    assert Syncwarp().lower(call).code == "warp_barrier()"
    call.expect_arity.assert_called_once_with(0)
    assert call.ctx.state.uses_warps is True


def test_an_integer_of_the_warp_is_given_by_the_dialect():
    ctx = context()
    ctx.dialect.warps.lane.return_value = "lane"
    value = WarpInteger(lambda syntax: syntax.lane()).lower_value(ctx, NODE)
    assert value == expression("lane", INT32)
    assert ctx.state.uses_warps is True


def test_the_warps_are_registered():
    registry = mock_of(IntrinsicRegistry)
    warps.register(registry)
    (stub, barrier), _ = registry.register.call_args
    assert stub is lang.syncwarp and isinstance(barrier, Syncwarp)
    registry.register_attribute.assert_not_called()


@pytest.mark.parametrize("stub, code", [(lang.warpsize, "size"), (lang.laneid, "lane")])
def test_each_integer_of_the_warp_has_its_own_code(stub, code):
    registry, ctx = mock_of(IntrinsicRegistry), context()
    warps.register(registry)
    ctx.dialect.warps.size.return_value = "size"
    ctx.dialect.warps.lane.return_value = "lane"
    (handler,) = [c.args[1] for c in registry.register_value.call_args_list
                  if c.args[0] is stub]
    assert handler.lower_value(ctx, NODE) == expression(code, INT32)
