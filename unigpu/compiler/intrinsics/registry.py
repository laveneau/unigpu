"""Registry of the primitives recognized by the translator (open/closed principle).

Each primitive (``syncthreads``, ``math.sqrt``, ``atomic.add``...) is
translated by an :class:`Intrinsic` object registered under the identity of
the matching Python object. Adding a primitive means registering a new
translator, without modifying the rest of the compiler.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from ...errors import TranslationError
from ..values import Expr, Value

if TYPE_CHECKING:  # pragma: no cover
    from ..context import FunctionContext
    from ..translators import Expressions


class CallSite(ABC):
    """Call of a primitive: AST node and translation services."""

    node: ast.Call
    name: str
    ctx: FunctionContext
    expressions: Expressions

    @property
    @abstractmethod
    def args(self) -> Tuple[ast.expr, ...]:
        """Positional arguments of the call."""

    @abstractmethod
    def keyword_args(self) -> Dict[str, ast.expr]:
        """Keyword arguments of the call.

        :raises TranslationError: for unpacked arguments (``**options``).
        """

    @abstractmethod
    def error(self, message: str) -> TranslationError:
        """Error located on the call."""

    @abstractmethod
    def expect_arity(self, *counts: int) -> None:
        """Check the number of positional arguments (and the absence of keyword arguments)."""

    @abstractmethod
    def value(self, index: int) -> Value:
        """Value of the ``index``-th argument."""

    @abstractmethod
    def scalar(self, index: int) -> Expr:
        """Scalar value of the ``index``-th argument."""

    @abstractmethod
    def scalars(self) -> Tuple[Expr, ...]:
        """Scalar values of every positional argument."""

    @abstractmethod
    def const_int(self, index: int, what: str) -> int:
        """Integer constant of the ``index``-th argument."""


@dataclass
class IntrinsicCall(CallSite):
    """Call of a primitive, read through the translators of expressions."""

    node: ast.Call
    name: str
    ctx: FunctionContext
    expressions: Expressions

    @property
    def args(self) -> Tuple[ast.expr, ...]:
        return tuple(self.node.args)

    def keyword_args(self) -> Dict[str, ast.expr]:
        if any(k.arg is None for k in self.node.keywords):
            raise self.error(f"{self.name}() does not accept **arguments")
        return {k.arg: k.value for k in self.node.keywords if k.arg is not None}

    def error(self, message: str) -> TranslationError:
        return self.ctx.error(message, self.node)

    def expect_arity(self, *counts: int) -> None:
        if self.node.keywords:
            raise self.error(f"{self.name}() does not accept keyword arguments")
        if len(self.node.args) not in counts:
            expected = " or ".join(str(c) for c in counts)
            raise self.error(f"{self.name}() expects {expected} argument(s), "
                             f"{len(self.node.args)} given")

    def value(self, index: int) -> Value:
        return self.expressions.value(self.node.args[index])

    def scalar(self, index: int) -> Expr:
        return self.expressions.scalar(self.node.args[index],
                                       f"a scalar value (argument of {self.name})")

    def scalars(self) -> Tuple[Expr, ...]:
        return tuple(self.scalar(i) for i in range(len(self.node.args)))

    def const_int(self, index: int, what: str) -> int:
        return self.expressions.const_int(self.node.args[index], what)


class Intrinsic(ABC):
    """Translator of a primitive call."""

    @abstractmethod
    def lower(self, site: CallSite) -> Value:
        """C value of the call."""


class AttributeIntrinsic(ABC):
    """Translator of an attribute access on a primitive (``threadIdx.x``...)."""

    @abstractmethod
    def lower_attribute(self, obj: Any, ctx: FunctionContext, node: ast.Attribute) -> Value:
        """C value of the attribute ``node.attr`` of ``obj``."""


class ValueIntrinsic(ABC):
    """Translator of a primitive read as a value (``laneid``, without call or attribute)."""

    @abstractmethod
    def lower_value(self, ctx: FunctionContext, node: ast.expr) -> Value:
        """C value of the primitive, which ``node`` names."""


class IntrinsicRegistry(ABC):
    """Associate Python objects with their translators."""

    @abstractmethod
    def register(self, obj: Any, intrinsic: Intrinsic) -> None:
        """Register the translator of the calls of ``obj``."""

    @abstractmethod
    def register_attribute(self, obj: Any, intrinsic: AttributeIntrinsic) -> None:
        """Register the translator of the attribute accesses of ``obj``."""

    @abstractmethod
    def register_value(self, obj: Any, intrinsic: ValueIntrinsic) -> None:
        """Register the translator of the value of ``obj``."""

    @abstractmethod
    def call(self, obj: Any) -> Optional[Intrinsic]:
        """Translator of the calls of ``obj`` (or ``None``)."""

    @abstractmethod
    def attribute(self, obj: Any) -> Optional[AttributeIntrinsic]:
        """Translator of the attributes of ``obj`` (or ``None``)."""

    @abstractmethod
    def value(self, obj: Any) -> Optional[ValueIntrinsic]:
        """Translator of the value of ``obj`` (or ``None``)."""


class IntrinsicTable(IntrinsicRegistry):
    """Translators found by the identity of their Python object."""

    def __init__(self) -> None:
        self._calls: Dict[int, Tuple[Any, Intrinsic]] = {}
        self._attributes: Dict[int, Tuple[Any, AttributeIntrinsic]] = {}
        self._values: Dict[int, Tuple[Any, ValueIntrinsic]] = {}

    def register(self, obj: Any, intrinsic: Intrinsic) -> None:
        self._calls[id(obj)] = (obj, intrinsic)

    def register_attribute(self, obj: Any, intrinsic: AttributeIntrinsic) -> None:
        self._attributes[id(obj)] = (obj, intrinsic)

    def register_value(self, obj: Any, intrinsic: ValueIntrinsic) -> None:
        self._values[id(obj)] = (obj, intrinsic)

    def call(self, obj: Any) -> Optional[Intrinsic]:
        entry = self._calls.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None

    def attribute(self, obj: Any) -> Optional[AttributeIntrinsic]:
        entry = self._attributes.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None

    def value(self, obj: Any) -> Optional[ValueIntrinsic]:
        entry = self._values.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None
