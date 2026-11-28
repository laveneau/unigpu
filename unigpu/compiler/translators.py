"""Interfaces of the translators of a function's body, for one inference pass."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, Sequence, Tuple, Type

from . import types as T
from .values import ArrayValue, Expr, Value

if TYPE_CHECKING:  # pragma: no cover
    from .context import FunctionContext


class Expressions(ABC):
    """Translation of Python expressions into values (:class:`Expr`, :class:`ArrayValue`...)."""

    @abstractmethod
    def value(self, node: ast.expr) -> Value:
        """Value of any expression."""

    @abstractmethod
    def scalar(self, node: ast.expr, what: str = "a scalar value") -> Expr:
        """Non-void scalar value.

        :raises TranslationError: if the expression is not a scalar.
        """

    @abstractmethod
    def integer(self, node: ast.expr, what: str = "an integer") -> Expr:
        """Integer (or boolean) scalar value."""

    @abstractmethod
    def const_int(self, node: ast.expr, what: str) -> int:
        """Integer constant known at compile time."""

    @abstractmethod
    def dtype(self, node: ast.expr) -> T.ScalarType:
        """Scalar type designated by an expression (``gpu.float32``, ``np.int32``, ``'f4'``...)."""

    @abstractmethod
    def element(self, array: ArrayValue, index: ast.expr, node: ast.AST) -> Expr:
        """Element ``array[index]`` (linearized access in C order)."""


class ExpressionVisitor(ABC):
    """Translator of some kinds of expression nodes, for :class:`Expressions`."""

    #: Kinds of nodes that the visitor translates.
    node_types: ClassVar[Tuple[Type[ast.expr], ...]]

    @abstractmethod
    def visit(self, node: ast.expr, expressions: Expressions) -> Value:
        """Value of ``node``; ``expressions`` translates its sub-expressions."""


class NodeVisitor(ExpressionVisitor):
    """Visitor whose method ``visit_<kind of node>`` translates each kind of node."""

    def visit(self, node: ast.expr, expressions: Expressions) -> Value:
        return dispatch(self, node, expressions)


class Statements(ABC):
    """Translation of Python statements into C, written to the context's writer."""

    #: translates the expressions of the statements.
    expressions: Expressions

    @abstractmethod
    def body(self, statements: Sequence[ast.stmt]) -> None:
        """Translate a sequence of statements."""

    @abstractmethod
    def loop(self, header: str, statements: Sequence[ast.stmt]) -> None:
        """Translate the body of a loop, in the block ``header { ... }``."""


class StatementVisitor(ABC):
    """Translator of some kinds of statements, for :class:`Statements`."""

    #: Kinds of statements that the visitor translates.
    node_types: ClassVar[Tuple[Type[ast.stmt], ...]]

    @abstractmethod
    def visit(self, node: ast.stmt, statements: Statements) -> None:
        """Translate ``node``; ``statements`` translates its body and its expressions."""


class StatementNodeVisitor(StatementVisitor):
    """Visitor whose method ``visit_<kind of statement>`` translates each kind of statement."""

    def visit(self, node: ast.stmt, statements: Statements) -> None:
        dispatch(self, node, statements)


def dispatch(visitor: object, node: ast.AST, translator: object) -> Any:
    """Result of the method ``visit_<kind of node>`` of ``visitor``."""
    return getattr(visitor, "visit_" + type(node).__name__)(node, translator)


class PassTranslators(Protocol):
    """Translators of the body of a function for one pass, sharing its context."""

    def __call__(self, ctx: FunctionContext) -> Statements:
        """Translator of the statements of ``ctx``'s function."""
