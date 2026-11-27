"""Values handled by the translator while analysing a kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple, Union

from .types import ArrayType, MemorySpace, ScalarType


@dataclass(frozen=True)
class Expr:
    """C scalar expression.

    :ivar code: C text of the expression.
    :ivar ty: scalar type, or ``None`` for an expression without value (``void``).
    :ivar weak: true if the value comes from a Python literal (weak typing).
    :ivar const: Python value if the expression is a known constant.
    :ivar lvalue: true if the expression can be assigned (array element, variable).
    """

    code: str
    ty: Optional[ScalarType]
    weak: bool = False
    const: Any = None
    lvalue: bool = False

    @classmethod
    def void(cls, code: str) -> Expr:
        """Expression without value (call of ``syncthreads()``...)."""
        return cls(code, None)

    @property
    def is_void(self) -> bool:
        return self.ty is None

    @property
    def is_const(self) -> bool:
        return self.const is not None


@dataclass(frozen=True)
class ArrayValue:
    """Array: C pointer, type and shapes (one :class:`Expr` per dimension)."""

    ptr: str
    aty: ArrayType
    shape: Tuple[Expr, ...] = field(default_factory=tuple)

    @property
    def ndim(self) -> int:
        return self.aty.ndim

    @property
    def dtype(self) -> ScalarType:
        return self.aty.dtype

    @property
    def space(self) -> MemorySpace:
        return self.aty.space


@dataclass(frozen=True)
class TupleValue:
    """Tuple of scalars (``grid(2)``, ``a.shape``...)."""

    items: Tuple[Expr, ...]


@dataclass(frozen=True)
class StaticValue:
    """Python object known at compile time (module, function, type, string...)."""

    obj: Any


Value = Union[Expr, ArrayValue, TupleValue, StaticValue]
