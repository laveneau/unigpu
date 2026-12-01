"""Values handled by the translator while analysing a kernel."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Tuple, Union

from .types import ArrayType, MemorySpace, ScalarType


class Expr(ABC):
    """C scalar expression.

    :ivar code: C text of the expression.
    :ivar ty: scalar type.
    :ivar weak: true if the value comes from a Python literal (weak typing).
    :ivar const: Python value if the expression is a known constant.
    :ivar lvalue: true if the expression can be assigned (array element, variable).
    """

    code: str
    ty: ScalarType
    weak: bool
    const: Any
    lvalue: bool

    @property
    @abstractmethod
    def is_const(self) -> bool:
        """Is the value of the expression known at compile time?"""


@dataclass(frozen=True)
class CExpression(Expr):
    """Expression of the generated code, with its type."""

    code: str
    ty: ScalarType
    weak: bool = False
    const: Any = None
    lvalue: bool = False

    @property
    def is_const(self) -> bool:
        """True if the expression holds a Python value."""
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
        """Read from the type of the array."""
        return self.aty.ndim

    @property
    def dtype(self) -> ScalarType:
        """Read from the type of the array."""
        return self.aty.dtype

    @property
    def space(self) -> MemorySpace:
        """Read from the type of the array."""
        return self.aty.space


class VoidValue(ABC):
    """C expression without value (call of ``syncthreads()``, of a function returning
    nothing...): it is only a statement."""

    code: str


@dataclass(frozen=True)
class VoidCall(VoidValue):
    """Call without value."""

    code: str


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


Value = Union[Expr, VoidValue, ArrayValue, TupleValue, StaticValue]
