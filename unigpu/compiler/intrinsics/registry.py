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
        """Read the keyword arguments of the call.

        :return: expression of each one, by name.
        :raises TranslationError: for unpacked arguments (``**options``).
        """

    @abstractmethod
    def error(self, message: str) -> TranslationError:
        """Build an error located on the call.

        :param message: text of the error.
        :return: the error, to be raised by the caller.
        """

    @abstractmethod
    def expect_arity(self, *counts: int) -> None:
        """Check the number of positional arguments (and the absence of keyword arguments).

        :param counts: the accepted numbers.
        :raises TranslationError: for another number, or a keyword argument.
        """

    @abstractmethod
    def value(self, index: int) -> Value:
        """Translate a positional argument.

        :param index: its position.
        :return: its value.
        """

    @abstractmethod
    def scalar(self, index: int) -> Expr:
        """Translate a positional argument that must be a scalar.

        :param index: its position.
        :return: its value.
        :raises TranslationError: if it is not a scalar.
        """

    @abstractmethod
    def scalars(self) -> Tuple[Expr, ...]:
        """Translate all the positional arguments, which must be scalars.

        :return: their values.
        :raises TranslationError: if one of them is not a scalar.
        """

    @abstractmethod
    def const_int(self, index: int, what: str) -> int:
        """Find the integer given by a positional argument.

        :param index: its position.
        :param what: what is expected, for the message.
        :return: the Python integer.
        :raises TranslationError: if it is not known at compile time.
        """


@dataclass
class IntrinsicCall(CallSite):
    """Call of a primitive, read through the translators of expressions."""

    node: ast.Call
    name: str
    ctx: FunctionContext
    expressions: Expressions

    @property
    def args(self) -> Tuple[ast.expr, ...]:
        """Read from the node of the call."""
        return tuple(self.node.args)

    def keyword_args(self) -> Dict[str, ast.expr]:
        """Read the node of the call."""
        if any(k.arg is None for k in self.node.keywords):
            raise self.error(f"{self.name}() does not accept **arguments")
        return {k.arg: k.value for k in self.node.keywords if k.arg is not None}

    def error(self, message: str) -> TranslationError:
        """Locate the error on the node of the call."""
        return self.ctx.error(message, self.node)

    def expect_arity(self, *counts: int) -> None:
        """Name the primitive in the messages."""
        if self.node.keywords:
            raise self.error(f"{self.name}() does not accept keyword arguments")
        if len(self.node.args) not in counts:
            expected = " or ".join(str(c) for c in counts)
            raise self.error(f"{self.name}() expects {expected} argument(s), "
                             f"{len(self.node.args)} given")

    def value(self, index: int) -> Value:
        """Delegate to the translator of the expressions."""
        return self.expressions.value(self.node.args[index])

    def scalar(self, index: int) -> Expr:
        """Name the primitive in the message."""
        return self.expressions.scalar(self.node.args[index],
                                       f"a scalar value (argument of {self.name})")

    def scalars(self) -> Tuple[Expr, ...]:
        """Translate the arguments from left to right."""
        return tuple(self.scalar(i) for i in range(len(self.node.args)))

    def const_int(self, index: int, what: str) -> int:
        """Delegate to the translator of the expressions."""
        return self.expressions.const_int(self.node.args[index], what)


class Intrinsic(ABC):
    """Translator of a primitive call."""

    @abstractmethod
    def lower(self, site: CallSite) -> Value:
        """Translate a call of the primitive.

        :param site: the call.
        :return: its value.
        :raises TranslationError: if the arguments are not those of the primitive.
        """


class AttributeIntrinsic(ABC):
    """Translator of an attribute access on a primitive (``threadIdx.x``...)."""

    @abstractmethod
    def lower_attribute(self, obj: Any, ctx: FunctionContext, node: ast.Attribute) -> Value:
        """Translate an attribute of the primitive.

        :param obj: the primitive.
        :param ctx: context of the function.
        :param node: the attribute (``node.attr`` is its name).
        :return: its value.
        :raises TranslationError: if the primitive does not have this attribute.
        """


class ValueIntrinsic(ABC):
    """Translator of a primitive read as a value (``laneid``, without call or attribute)."""

    @abstractmethod
    def lower_value(self, ctx: FunctionContext, node: ast.expr) -> Value:
        """Translate the primitive itself.

        :param ctx: context of the function.
        :param node: expression that names the primitive.
        :return: its value.
        """


class IntrinsicRegistry(ABC):
    """Associate Python objects with their translators."""

    @abstractmethod
    def register(self, obj: Any, intrinsic: Intrinsic) -> None:
        """Register the translator of the calls of an object.

        :param obj: the Python object.
        :param intrinsic: its translator.
        """

    @abstractmethod
    def register_attribute(self, obj: Any, intrinsic: AttributeIntrinsic) -> None:
        """Register the translator of the attributes of an object.

        :param obj: the Python object.
        :param intrinsic: its translator.
        """

    @abstractmethod
    def register_value(self, obj: Any, intrinsic: ValueIntrinsic) -> None:
        """Register the translator of the value of an object.

        :param obj: the Python object.
        :param intrinsic: its translator.
        """

    @abstractmethod
    def call(self, obj: Any) -> Optional[Intrinsic]:
        """Find the translator of the calls of an object.

        :param obj: any Python object.
        :return: its translator, ``None`` if there is none.
        """

    @abstractmethod
    def attribute(self, obj: Any) -> Optional[AttributeIntrinsic]:
        """Find the translator of the attributes of an object.

        :param obj: any Python object.
        :return: its translator, ``None`` if there is none.
        """

    @abstractmethod
    def value(self, obj: Any) -> Optional[ValueIntrinsic]:
        """Find the translator of the value of an object.

        :param obj: any Python object.
        :return: its translator, ``None`` if there is none.
        """


class IntrinsicTable(IntrinsicRegistry):
    """Translators found by the identity of their Python object."""

    def __init__(self) -> None:
        """Start without any translator."""
        self._calls: Dict[int, Tuple[Any, Intrinsic]] = {}
        self._attributes: Dict[int, Tuple[Any, AttributeIntrinsic]] = {}
        self._values: Dict[int, Tuple[Any, ValueIntrinsic]] = {}

    def register(self, obj: Any, intrinsic: Intrinsic) -> None:
        """Keep the object with its translator, so that its ``id`` is never used by another one."""
        self._calls[id(obj)] = (obj, intrinsic)

    def register_attribute(self, obj: Any, intrinsic: AttributeIntrinsic) -> None:
        """Keep the object, as :meth:`register` does."""
        self._attributes[id(obj)] = (obj, intrinsic)

    def register_value(self, obj: Any, intrinsic: ValueIntrinsic) -> None:
        """Keep the object, as :meth:`register` does."""
        self._values[id(obj)] = (obj, intrinsic)

    def call(self, obj: Any) -> Optional[Intrinsic]:
        """Look for the identity of the object: it may have no hash, or be equal to another one."""
        entry = self._calls.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None

    def attribute(self, obj: Any) -> Optional[AttributeIntrinsic]:
        """Look for the identity of the object, as :meth:`call` does."""
        entry = self._attributes.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None

    def value(self, obj: Any) -> Optional[ValueIntrinsic]:
        """Look for the identity of the object, as :meth:`call` does."""
        entry = self._values.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None
