"""Memory spaces: ``shared.array``, ``local.array`` and ``const.array_like``."""

from __future__ import annotations

import ast
from typing import Optional, Tuple

import numpy as np

from ... import lang
from .. import types as T
from ..dialects.base import DYNAMIC_SHARED_BYTES
from ..naming import c_identifier
from ..values import ArrayValue, CExpression, PointerArray, StaticValue, Value
from .registry import CallSite, Intrinsic, IntrinsicRegistry


def _argument(site: CallSite, position: int, keyword: str) -> Optional[ast.expr]:
    args = site.args
    if len(args) > position:
        return args[position]
    return site.keyword_args().get(keyword)


class ArrayDeclaration(Intrinsic):
    """``shared.array(shape, dtype)`` and ``local.array(shape, dtype)``.

    The shape and the type must be known at compile time. The array is
    declared at the top of the function; its C name is that of the Python
    variable.
    """

    _ALLOWED_KEYWORDS = frozenset({"shape", "dtype", "alignment"})

    def __init__(self, space: T.MemorySpace):
        self.space = space

    def lower(self, site: CallSite) -> Value:
        unknown = set(site.keyword_args()) - self._ALLOWED_KEYWORDS
        if unknown:
            raise site.error(f"{site.name}(): unknown argument(s) {sorted(unknown)}")
        shape_node = _argument(site, 0, "shape")
        dtype_node = _argument(site, 1, "dtype")
        if shape_node is None or dtype_node is None:
            raise site.error(f"{site.name}(shape, dtype) expects a shape and a type")
        dtype = T.storage_type(site.expressions.dtype(dtype_node))
        shape = self._shape(site, shape_node)
        if self.space is T.MemorySpace.SHARED:
            site.ctx.require_kernel("shared.array()", site.node)
            if shape == (0,):
                return self._dynamic(site, dtype)
        if any(extent <= 0 for extent in shape):
            raise site.error(f"{site.name}(): the dimensions must be positive: {shape}")
        return self._static(site, dtype, shape)

    @staticmethod
    def _shape(site: CallSite, node: ast.expr) -> Tuple[int, ...]:
        what = "a constant array size"
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(site.expressions.const_int(e, what) for e in node.elts)
        return (site.expressions.const_int(node, what),)

    def _static(self, site: CallSite, dtype: T.ScalarType, shape: Tuple[int, ...]) -> ArrayValue:
        ctx = site.ctx
        hint = ctx.state.binding_hint
        name = ctx.state.names.unique(c_identifier(hint) if hint else f"_ug_{self.space.value}")
        size = int(np.prod(shape))
        cty = ctx.dialect.storage_ctype(dtype)
        declare = (ctx.dialect.shared_declaration if self.space is T.MemorySpace.SHARED
                   else ctx.dialect.local_declaration)
        described = shape[0] if len(shape) == 1 else shape
        ctx.declare(f"{declare(cty, name, size)}  // {self.space.value}.array({described})")
        extents = tuple(CExpression(str(s), T.INT32, const=s) for s in shape)
        return PointerArray(name, T.ContiguousArrayType(dtype, len(shape), self.space), extents)

    @staticmethod
    def _dynamic(site: CallSite, dtype: T.ScalarType) -> ArrayValue:
        ctx = site.ctx
        ctx.state.uses_dynamic_shared = True
        cty = ctx.dialect.storage_ctype(dtype)
        length = CExpression(f"({DYNAMIC_SHARED_BYTES} / {dtype.bits // 8})", T.INT32)
        return PointerArray(ctx.dialect.dynamic_shared_view(cty),
                            T.ContiguousArrayType(dtype, 1, T.MemorySpace.SHARED), (length,))


class ConstantArray(Intrinsic):
    """``const.array_like(global_array)``: frozen copy in constant memory."""

    def lower(self, site: CallSite) -> Value:
        site.expect_arity(1)
        value = site.value(0)
        if not (isinstance(value, StaticValue) and isinstance(value.obj, np.ndarray)):
            raise site.error("const.array_like() expects a global NumPy array of the module")
        return site.ctx.program.constant_array(value.obj, site.ctx.state.binding_hint)


def register(registry: IntrinsicRegistry) -> None:
    """Register the memory allocation primitives."""
    registry.register(lang.shared.array, ArrayDeclaration(T.MemorySpace.SHARED))
    registry.register(lang.local.array, ArrayDeclaration(T.MemorySpace.LOCAL))
    registry.register(lang.const.array_like, ConstantArray())
