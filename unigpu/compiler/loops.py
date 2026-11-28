"""``for i in range(...)`` loops, translated to C ``for`` loops."""

from __future__ import annotations

import ast
import builtins
from abc import ABC
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

from . import types as T
from .context import FunctionContext
from .naming import c_identifier
from .text import is_identifier, strip_parens
from .translators import Expressions, StatementNodeVisitor, Statements
from .values import CExpression, Expr, StaticValue

#: Start, stop and step (``None``: 1) of a ``range``.
Bounds = Tuple[Expr, Expr, Optional[Expr]]


class LoopCounter(ABC):
    """Variable of a ``range`` loop, counting up (or down) to its stop bound."""

    #: C name of the variable.
    var: str
    #: type of the variable.
    ty: T.ScalarType
    #: C code of the stop bound.
    stop: str

    def header(self, init: str, step: Optional[Expr], increment: str) -> str:
        """``for`` header starting with ``init``, adding ``step`` (of C code ``increment``)."""
        if step is None or step.const == 1:
            return f"for ({init}; {self.var} < {self.stop}; {self.var}++)"
        return f"for ({init}; {self._condition(step, increment)}; {self.var} += {increment})"

    def _condition(self, step: Expr, increment: str) -> str:
        """Condition of continuation: its direction depends on the sign of ``step``."""
        if step.is_const:
            return f"{self.var} {'<' if step.const > 0 else '>'} {self.stop}"
        return f"({increment} > 0) ? ({self.var} < {self.stop}) : ({self.var} > {self.stop})"


@dataclass(frozen=True)
class RangeCounter(LoopCounter):
    """Counter of a ``range`` loop."""

    var: str
    ty: T.ScalarType
    stop: str


class RangeLoopVisitor(StatementNodeVisitor):
    """``for`` loops over a ``range``."""

    node_types = (ast.For,)

    def __init__(self, ctx: FunctionContext):
        self.ctx = ctx

    def visit_For(self, node: ast.For, statements: Statements) -> None:
        if node.orelse:
            raise self.ctx.error("for ... else is not supported", node)
        bounds = self._bounds(node, statements.expressions)
        name = self._loop_variable(node)
        ty = self._declare(name, bounds)
        start, stop, step = bounds
        with self._stop_bound(stop, ty) as stop_code:
            counter = RangeCounter(c_identifier(name), ty, stop_code)
            statements.loop(self._header(counter, start, step), node.body)

    def _bounds(self, node: ast.For, expressions: Expressions) -> Bounds:
        call = self._range_call(node, expressions)
        args = [expressions.integer(a, "an integer (bound of range)") for a in call.args]
        if len(args) == 1:
            return CExpression("0", T.INT32, weak=True, const=0), args[0], None
        return args[0], args[1], (args[2] if len(args) == 3 else None)

    def _range_call(self, node: ast.For, expressions: Expressions) -> ast.Call:
        """:raises TranslationError: if the loop does not iterate over ``range(...)``."""
        call = node.iter
        if not (isinstance(call, ast.Call) and _is_range(expressions.value(call.func))):
            raise self.ctx.error("only \"for i in range(...)\" loops are supported", node)
        if call.keywords or not 1 <= len(call.args) <= 3:
            raise self.ctx.error("range() expects 1 to 3 arguments", node)
        return call

    def _loop_variable(self, node: ast.For) -> str:
        """:raises TranslationError: if the loop variable is not a name, or is a parameter."""
        if not isinstance(node.target, ast.Name):
            raise self.ctx.error("the loop variable must be a plain name", node)
        variable = self.ctx.scope.variable(node.target.id)
        if variable is not None and variable.parameter:
            raise self.ctx.error("a parameter cannot be used as a loop variable", node)
        return node.target.id

    def _declare(self, name: str, bounds: Bounds) -> T.ScalarType:
        """Type of the loop variable ``name``, wide enough for the bounds."""
        ty, weak = T.unify_all(((b.ty, b.weak) for b in bounds if b is not None),
                               self.ctx.default_float)
        if self.ctx.scope.assign(name, T.INT32 if ty.is_bool else ty, weak):
            self.ctx.mark_changed()
        self.ctx.mark_assigned(name)
        return self.ctx.scope.variable(name).ty

    @contextmanager
    def _stop_bound(self, stop: Expr, ty: T.ScalarType) -> Iterator[str]:
        """C code of the stop bound: range() evaluates it once, so a bound that may
        change is stored in a temporary, in a block around the loop."""
        code = self.ctx.coerce(stop, ty)
        if self._is_invariant(stop):
            yield code
            return
        temporary = self.ctx.temporary("_ug_stop")
        with self.ctx.writer.block(""):
            self.ctx.writer.line(f"{self.ctx.dialect.ctype(ty)} {temporary} = "
                                 f"{strip_parens(code)};")
            yield temporary

    def _is_invariant(self, expr: Expr) -> bool:
        return expr.is_const or (is_identifier(expr.code)
                                 and expr.code in self.ctx.invariant_names)

    def _header(self, counter: LoopCounter, start: Expr, step: Optional[Expr]) -> str:
        """:raises TranslationError: if the step is zero."""
        if step is not None and step.is_const and step.const == 0:
            raise self.ctx.error("the step of range() cannot be zero")
        init = f"{counter.var} = {strip_parens(self.ctx.coerce(start, counter.ty))}"
        increment = "" if step is None else self.ctx.coerce(step, counter.ty)
        return counter.header(init, step, increment)


def _is_range(callee: object) -> bool:
    return isinstance(callee, StaticValue) and callee.obj is builtins.range
