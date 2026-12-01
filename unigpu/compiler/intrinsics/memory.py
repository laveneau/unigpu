"""Memory spaces: ``shared.array``, ``local.array`` and ``const.array_like``."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from ... import lang
from .. import types as T
from ..dialects.names import DYNAMIC_SHARED_BYTES
from ..naming import c_identifier
from ..values import ArrayValue, CExpression, PointerArray, StaticValue, Value
from .registry import CallSite, Intrinsic, IntrinsicRegistry

if TYPE_CHECKING:  # pragma: no cover
    from ..context import FunctionContext


def _argument(site: CallSite, position: int, keyword: str) -> Optional[ast.expr]:
    """Find an argument, given by position or by name.

    :param site: the call.
    :param position: its position.
    :param keyword: its name.
    :return: its expression, ``None`` if it is missing.
    """
    args = site.args
    if len(args) > position:
        return args[position]
    return site.keyword_args().get(keyword)


class ArrayDeclaration(Intrinsic):
    """``shared.array(shape, dtype)`` and ``local.array(shape, dtype)``.

    The shape and the type must be known at compile time. The array is
    declared at the top of the function; its C name is that of the Python
    variable.

    :param space: memory space of the arrays.
    """

    _ALLOWED_KEYWORDS = frozenset({"shape", "dtype", "alignment"})

    def __init__(self, space: T.MemorySpace):
        """Keep the memory space."""
        self.space = space

    def lower(self, site: CallSite) -> Value:
        """Shared arrays are only for the kernel itself; those of size 0 are the dynamic memory."""
        self._check_keywords(site)
        dtype, shape = self._type_and_shape(site)
        if self.space is T.MemorySpace.SHARED:
            site.ctx.require_kernel("shared.array()", site.node)
            if shape == (0,):
                return self._dynamic(site, dtype)
        if any(extent <= 0 for extent in shape):
            raise site.error(f"{site.name}(): the dimensions must be positive: {shape}")
        return self._static(site, dtype, shape)

    def _check_keywords(self, site: CallSite) -> None:
        """Check the names of the arguments.

        :param site: the call.
        :raises TranslationError: for an unknown keyword argument.
        """
        unknown = set(site.keyword_args()) - self._ALLOWED_KEYWORDS
        if unknown:
            raise site.error(f"{site.name}(): unknown argument(s) {sorted(unknown)}")

    def _type_and_shape(self, site: CallSite) -> Tuple[T.ScalarType, Tuple[int, ...]]:
        """Read the type of the elements and the shape of the array.

        :param site: the call.
        :return: the type that stores the elements, and the size of each dimension.
        :raises TranslationError: if one of them is missing.
        """
        shape_node = _argument(site, 0, "shape")
        dtype_node = _argument(site, 1, "dtype")
        if shape_node is None or dtype_node is None:
            raise site.error(f"{site.name}(shape, dtype) expects a shape and a type")
        return T.storage_type(site.expressions.dtype(dtype_node)), self._shape(site, shape_node)

    @staticmethod
    def _shape(site: CallSite, node: ast.expr) -> Tuple[int, ...]:
        """Read the shape, an integer or a tuple.

        :param site: the call.
        :param node: expression of the shape.
        :return: size of each dimension.
        :raises TranslationError: if a size is not a constant.
        """
        what = "a constant array size"
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(site.expressions.const_int(e, what) for e in node.elts)
        return (site.expressions.const_int(node, what),)

    def _static(self, site: CallSite, dtype: T.ScalarType, shape: Tuple[int, ...]) -> ArrayValue:
        """Declare an array whose size is known.

        :param site: the call.
        :param dtype: type that stores the elements.
        :param shape: size of each dimension.
        :return: the array.
        """
        ctx = site.ctx
        name = self._unique_name(ctx)
        cty = ctx.dialect.storage_ctype(dtype)
        declare = (ctx.dialect.shared_declaration if self.space is T.MemorySpace.SHARED
                   else ctx.dialect.local_declaration)
        described = shape[0] if len(shape) == 1 else shape
        ctx.declare(f"{declare(cty, name, int(np.prod(shape)))}  "
                    f"// {self.space.value}.array({described})")
        extents = tuple(CExpression(str(s), T.INT32, const=s) for s in shape)
        return PointerArray(name, T.ContiguousArrayType(dtype, len(shape), self.space), extents)

    def _unique_name(self, ctx: FunctionContext) -> str:
        """Name an array after its Python variable, if it is assigned to one.

        :param ctx: context of the function.
        :return: C name.
        """
        hint = ctx.state.binding_hint
        return ctx.state.names.unique(c_identifier(hint) if hint else f"_ug_{self.space.value}")

    @staticmethod
    def _dynamic(site: CallSite, dtype: T.ScalarType) -> ArrayValue:
        """Use the dynamic shared memory, which is a parameter of the kernel.

        :param site: the call.
        :param dtype: type that stores the elements.
        :return: array with one dimension, whose size is only known at launch.
        """
        ctx = site.ctx
        ctx.state.uses_dynamic_shared = True
        cty = ctx.dialect.storage_ctype(dtype)
        length = CExpression(f"({DYNAMIC_SHARED_BYTES} / {dtype.bits // 8})", T.INT32)
        return PointerArray(ctx.dialect.dynamic_shared_view(cty),
                            T.ContiguousArrayType(dtype, 1, T.MemorySpace.SHARED), (length,))


class ConstantArray(Intrinsic):
    """``const.array_like(global_array)``: frozen copy in constant memory."""

    def lower(self, site: CallSite) -> Value:
        """Use the contents of the array during the translation; the program then holds them."""
        site.expect_arity(1)
        value = site.value(0)
        if not (isinstance(value, StaticValue) and isinstance(value.obj, np.ndarray)):
            raise site.error("const.array_like() expects a global NumPy array of the module")
        return site.ctx.program.constant_array(value.obj, site.ctx.state.binding_hint)


def register(registry: IntrinsicRegistry) -> None:
    """Register the memory allocation primitives.

    :param registry: where they are registered.
    """
    registry.register(lang.shared.array, ArrayDeclaration(T.MemorySpace.SHARED))
    registry.register(lang.local.array, ArrayDeclaration(T.MemorySpace.LOCAL))
    registry.register(lang.const.array_like, ConstantArray())
