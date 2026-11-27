"""Values handled by the translator while analysing a kernel."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple, Union

from .types import ArrayType, MemorySpace, ScalarType


class Expr(ABC):
    """C scalar expression.

    :ivar code: C text of the expression.
    :ivar ty: scalar type, or ``None`` for an expression without value (``void``).
    :ivar weak: true if the value comes from a Python literal (weak typing).
    :ivar const: Python value if the expression is a known constant.
    :ivar lvalue: true if the expression can be assigned (array element, variable).
    """

    code: str
    ty: Optional[ScalarType]
    weak: bool
    const: Any
    lvalue: bool

    @property
    @abstractmethod
    def is_void(self) -> bool:
        """Is the expression without value?"""

    @property
    @abstractmethod
    def is_const(self) -> bool:
        """Is the value of the expression known at compile time?"""


@dataclass(frozen=True)
class CExpression(Expr):
    """Expression of the generated code, with its type."""

    code: str
    ty: Optional[ScalarType]
    weak: bool = False
    const: Any = None
    lvalue: bool = False

    @classmethod
    def void(cls, code: str) -> CExpression:
        """Expression without value (call of ``syncthreads()``...)."""
        return cls(code, None)

    @property
    def is_void(self) -> bool:
        return self.ty is None

    @property
    def is_const(self) -> bool:
        return self.const is not None


class ArrayValue(ABC):
    """Array: C pointer, type and shapes (one :class:`Expr` per dimension)."""

    ptr: str
    aty: ArrayType
    shape: Tuple[Expr, ...]

    @property
    @abstractmethod
    def ndim(self) -> int:
        """Number of dimensions."""

    @property
    @abstractmethod
    def dtype(self) -> ScalarType:
        """Type of the elements."""

    @property
    @abstractmethod
    def space(self) -> MemorySpace:
        """Memory space of the elements."""


@dataclass(frozen=True)
class PointerArray(ArrayValue):
    """Array reached through a C pointer, its dimensions given apart."""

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


class TupleValue(ABC):
    """Tuple of scalars (``grid(2)``, ``a.shape``...)."""

    items: Tuple[Expr, ...]


@dataclass(frozen=True)
class ScalarTuple(TupleValue):
    """Tuple of scalar expressions."""

    items: Tuple[Expr, ...]


class StaticValue(ABC):
    """Python object known at compile time (module, function, type, string...)."""

    obj: Any


@dataclass(frozen=True)
class CompileTimeObject(StaticValue):
    """Python object that the translator reads instead of translating it."""

    obj: Any


Value = Union[Expr, ArrayValue, TupleValue, StaticValue]
