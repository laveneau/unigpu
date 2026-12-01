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
        """Translate any expression.

        :param node: the expression.
        :return: its value.
        :raises TranslationError: if the expression is not supported in a kernel.
        """

    @abstractmethod
    def scalar(self, node: ast.expr, what: str = "a scalar value") -> Expr:
        """Translate an expression that must be a scalar.

        :param node: the expression.
        :param what: what is expected, for the message.
        :return: its value.
        :raises TranslationError: if the expression is not a scalar.
        """

    @abstractmethod
    def integer(self, node: ast.expr, what: str = "an integer") -> Expr:
        """Translate an expression that must be an integer (or a boolean).

        :param node: the expression.
        :param what: what is expected, for the message.
        :return: its value.
        :raises TranslationError: if the expression is not a scalar, or is a float.
        """

    @abstractmethod
    def const_int(self, node: ast.expr, what: str) -> int:
        """Find an integer known at compile time.

        :param node: the expression.
        :param what: what is expected, for the message.
        :return: the Python integer.
        :raises TranslationError: if the expression is not such a constant.
        """

    @abstractmethod
    def dtype(self, node: ast.expr) -> T.ScalarType:
        """Find the scalar type designated by an expression (``gpu.float32``, ``np.int32``,
        ``'f4'``...).

        :param node: the expression.
        :return: the scalar type.
        :raises TranslationError: if the expression does not designate a type.
        """

    @abstractmethod
    def element(self, array: ArrayValue, index: ast.expr, node: ast.AST) -> Expr:
        """Translate ``array[index]`` (linearized access in C order).

        :param array: the array.
        :param index: its index, or the tuple of its indices.
        :param node: the whole access, for the messages.
        :return: the element, which can be assigned unless the array is read-only.
        :raises TranslationError: for a slice, or if the number of indices is wrong.
        """


class ExpressionVisitor(ABC):
    """Translator of some kinds of expression nodes, for :class:`Expressions`."""

    #: Kinds of nodes that the visitor translates.
    node_types: ClassVar[Tuple[Type[ast.expr], ...]]

    @abstractmethod
    def visit(self, node: ast.expr, expressions: Expressions) -> Value:
        """Translate an expression of one of the kinds of :attr:`node_types`.

        :param node: the expression.
        :param expressions: translates its sub-expressions.
        :return: its value.
        :raises TranslationError: if it is not supported in a kernel.
        """


class NodeVisitor(ExpressionVisitor):
    """Visitor whose method ``visit_<kind of node>`` translates each kind of node."""

    def visit(self, node: ast.expr, expressions: Expressions) -> Value:
        """Call the method of the kind of node."""
        return dispatch(self, node, expressions)


class Statements(ABC):
    """Translation of Python statements into C, written to the context's writer."""

    #: translates the expressions of the statements.
    expressions: Expressions

    @abstractmethod
    def body(self, statements: Sequence[ast.stmt]) -> None:
        """Translate a sequence of statements.

        :param statements: the statements, in order.
        :raises TranslationError: if one of them is not supported in a kernel.
        """

    @abstractmethod
    def loop(self, header: str, statements: Sequence[ast.stmt]) -> None:
        """Translate the body of a loop, in the block ``header { ... }``.

        :param header: what precedes the brace, in C.
        :param statements: the statements of the body.
        :raises TranslationError: if one of them is not supported in a kernel.
        """


class StatementVisitor(ABC):
    """Translator of some kinds of statements, for :class:`Statements`."""

    #: Kinds of statements that the visitor translates.
    node_types: ClassVar[Tuple[Type[ast.stmt], ...]]

    @abstractmethod
    def visit(self, node: ast.stmt, statements: Statements) -> None:
        """Translate a statement of one of the kinds of :attr:`node_types`.

        :param node: the statement.
        :param statements: translates its body, and gives the translator of its expressions.
        :raises TranslationError: if it is not supported in a kernel.
        """


class StatementNodeVisitor(StatementVisitor):
    """Visitor whose method ``visit_<kind of statement>`` translates each kind of statement."""

    def visit(self, node: ast.stmt, statements: Statements) -> None:
        """Call the method of the kind of statement."""
        dispatch(self, node, statements)


def dispatch(visitor: object, node: ast.AST, translator: object) -> Any:
    """Call the method ``visit_<kind of node>`` of a visitor.

    :param visitor: object that has the method.
    :param node: node to translate.
    :param translator: second argument of the method, after the node.
    :return: result of the method.
    """
    return getattr(visitor, "visit_" + type(node).__name__)(node, translator)


class PassTranslators(Protocol):
    """Translators of the body of a function for one pass, sharing its context."""

    def __call__(self, ctx: FunctionContext) -> Statements:
        """Create the translators of a pass.

        :param ctx: context of the function.
        :return: translator of its statements.
        """
