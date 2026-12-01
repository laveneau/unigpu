"""Targets of the assignments: variables, array elements and their tuples."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Set, Tuple, Union

from ..errors import TranslationError
from . import types as T
from .context import FunctionContext
from .naming import c_identifier
from .text import strip_parens
from .translators import Expressions
from .values import ArrayValue, CExpression, Expr, TupleValue, Value


class Targets(ABC):
    """Assignment of values to the targets of the assignments."""

    @abstractmethod
    def assign(self, target: ast.expr, value: Value, value_node: Optional[ast.expr]) -> None:
        """Translate ``target = value``.

        :param target: a name, an element, or several targets to unpack to.
        :param value: the assigned value.
        :param value_node: the assigned expression (to unpack it safely), ``None`` if it is an
            item already unpacked.
        :raises TranslationError: for a value that cannot be assigned to ``target``.
        """

    @abstractmethod
    def store(self, target: ast.expr, value: Expr, augmented: str = "") -> None:
        """Translate ``target <augmented>= value``, for a variable or an array element.

        :param target: the variable or the element.
        :param value: the scalar to store.
        :param augmented: C operator, empty for a simple assignment.
        :raises TranslationError: for another target, or a constant element.
        """


class TargetStore(Targets):
    """Targets written to ``ctx.writer``; their variables are declared in ``ctx.scope``.

    :param ctx: context of the function.
    :param expressions: translates the array elements that are assigned.
    """

    def __init__(self, ctx: FunctionContext, expressions: Expressions):
        """Keep the collaborators."""
        self.ctx = ctx
        self.expressions = expressions

    def assign(self, target: ast.expr, value: Value, value_node: Optional[ast.expr]) -> None:
        """Unpack a tuple, name an array without any code, or store a scalar."""
        if isinstance(target, (ast.Tuple, ast.List)):
            self._unpack(target, value, value_node)
        elif isinstance(target, ast.Name) and isinstance(value, ArrayValue):
            self.ctx.scope.bind_array(target.id, value)
        elif isinstance(value, Expr):
            self.store(target, value)
        else:
            raise self._not_assignable(target, value)

    def _not_assignable(self, target: ast.expr, value: Value) -> TranslationError:
        """Explain why a value cannot be assigned.

        :param target: the target.
        :param value: the assigned value.
        :return: the error to raise.
        """
        if isinstance(value, TupleValue):
            return self.ctx.error("a tuple cannot be assigned to a single variable "
                                  "(write a, b = ...)", target)
        return self.ctx.error("value that cannot be assigned to a variable (only scalars "
                              "and arrays can)", target)

    def _unpack(self, target: Union[ast.Tuple, ast.List], value: Value,
                value_node: Optional[ast.expr]) -> None:
        """Assign each item of a tuple to its target.

        :param target: the targets.
        :param value: the assigned value.
        :param value_node: the assigned expression; the items of a literal tuple can read the
            targets.
        :raises TranslationError: if the value is not a tuple with as many items as targets.
        """
        if not isinstance(value, TupleValue):
            raise self.ctx.error("unpacking of a value that is not a tuple", target)
        if len(value.items) != len(target.elts):
            raise self.ctx.error(f"unpacking: {len(target.elts)} targets for "
                                 f"{len(value.items)} values", target)
        items: Sequence[Expr] = value.items
        if isinstance(value_node, (ast.Tuple, ast.List)):
            items = self._protect_from_overwrite(target, items)
        for element, item in zip(target.elts, items):
            self.assign(element, item, None)

    def _protect_from_overwrite(self, target: ast.expr, items: Sequence[Expr]) -> List[Expr]:
        """Copy to temporaries the values that read a target, as in ``a, b = b, a``.

        :param target: the targets.
        :param items: the assigned values.
        :return: the values to assign, in the same order.
        """
        targets = {c_identifier(n.id) for n in ast.walk(target) if isinstance(n, ast.Name)}
        return [self._protected(item, targets) for item in items]

    def _protected(self, item: Expr, targets: Set[str]) -> Expr:
        """Copy a value to a temporary if it reads a target.

        :param item: the value.
        :param targets: C names of the variables that are assigned.
        :return: the temporary, or the value itself if it reads none of them.
        """
        if item.is_const or not set(re.findall(r"[A-Za-z_]\w*", item.code)) & targets:
            return item
        temporary = self.ctx.temporary()
        self.ctx.writer.line(f"{self.ctx.dialect.ctype(item.ty)} {temporary} = "
                             f"{strip_parens(item.code)};")
        return CExpression(temporary, item.ty, item.weak)

    def store(self, target: ast.expr, value: Expr, augmented: str = "") -> None:
        """Convert the value to the type of its destination."""
        ty, destination = self._destination(target, value)
        self.ctx.writer.line(f"{destination} {augmented}= "
                             f"{strip_parens(self.ctx.coerce(value, ty))};")

    def _destination(self, target: ast.expr, value: Expr) -> Tuple[T.ScalarType, str]:
        """Find where a value is stored.

        :param target: the variable or the element.
        :param value: the value, which can widen the type of a variable.
        :return: type and C code of the destination.
        :raises TranslationError: for another target, or a constant element.
        """
        if isinstance(target, ast.Name):
            return self._variable(target.id, value)
        if isinstance(target, ast.Subscript):
            return self._element(target)
        raise self.ctx.error("unsupported assignment target (only names and "
                             "array elements)", target)

    def _variable(self, name: str, value: Expr) -> Tuple[T.ScalarType, str]:
        """Assign a value to a variable, in the context.

        :param name: Python name of the variable.
        :param value: the value.
        :return: type and C name of the variable.
        """
        return self.ctx.assign(name, value.ty, value.weak), c_identifier(name)

    def _element(self, target: ast.Subscript) -> Tuple[T.ScalarType, str]:
        """Find the element where a value is stored.

        :param target: the element.
        :return: its type and its C code.
        :raises TranslationError: if it cannot be modified.
        """
        element = self.expressions.value(target)
        if not (isinstance(element, Expr) and element.lvalue):
            raise self.ctx.error("this element cannot be modified (constant memory or "
                                 "array dimension)", target)
        return element.ty, element.code
