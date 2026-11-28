"""Thread position: ``threadIdx``, ``blockIdx``, ``blockDim``, ``gridDim``,
``grid`` and ``gridsize``."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any, Callable

from ... import lang
from .. import types as T
from ..values import CExpression, ScalarTuple, Value
from .registry import AttributeIntrinsic, CallSite, Intrinsic, IntrinsicRegistry

if TYPE_CHECKING:  # pragma: no cover
    from ..context import FunctionContext

_AXES = {"x": 0, "y": 1, "z": 2}


class GeometryAttribute(AttributeIntrinsic):
    """``threadIdx.x`` → ``get_local_id(0)`` (OpenCL), ``_ug_tid.x`` (Metal)..."""

    def lower_attribute(self, obj: Any, ctx: FunctionContext, node: ast.Attribute) -> Value:
        if node.attr not in _AXES:
            raise ctx.error(f"{obj!r} only has the components x, y and z", node)
        return CExpression(ctx.dialect.geometry(obj.kind, _AXES[node.attr]), T.INT32)


class GridFunction(Intrinsic):
    """``grid(n)`` and ``gridsize(n)``: an integer (n = 1) or a tuple (n = 2, 3)."""

    def __init__(self, axis_code: Callable[[Any, int], str]):
        self._axis_code = axis_code

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(1)
        ndim = site.const_int(0, "the number of dimensions (1, 2 or 3)")
        if ndim not in (1, 2, 3):
            raise site.error(f"{site.name}(): the number of dimensions must be 1, 2 or 3")
        items = tuple(CExpression(self._axis_code(site.ctx.dialect, axis), T.INT32)
                      for axis in range(ndim))
        return items[0] if ndim == 1 else ScalarTuple(items)


def register(registry: IntrinsicRegistry) -> None:
    """Register the position primitives."""
    geometry = GeometryAttribute()
    for stub in (lang.threadIdx, lang.blockIdx, lang.blockDim, lang.gridDim):
        registry.register_attribute(stub, geometry)
    registry.register(lang.grid, GridFunction(lambda d, axis: d.global_index(axis)))
    registry.register(lang.gridsize, GridFunction(lambda d, axis: d.global_size(axis)))
