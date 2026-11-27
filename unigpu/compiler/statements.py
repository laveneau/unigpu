"""Translation of Python statements into C statements."""

from __future__ import annotations

import ast
import builtins
import re
from typing import Optional, Sequence

from ..errors import TranslationError
from . import types as T
from .text import is_identifier, strip_parens
from .context import FunctionContext
from .expressions import binary_operator
from .naming import c_identifier
from .operators import Operators
from .translators import Expressions, Statements
from .values import ArrayValue, CExpression, Expr, StaticValue, TupleValue, Value

_COMPACT_OPERATORS = ("+", "-", "*", "/")


class StatementTranslator(Statements):
    """Statement visitor: writes the C code to ``ctx.writer``.

    :param expressions: translates the expressions of the statements.
    :param operators: lowers the operator of the augmented assignments.
    """

    def __init__(self, ctx: FunctionContext, expressions: Expressions,
                 operators: Operators):
        self.ctx = ctx
        self.expressions = expressions
        self.operators = operators

    @property
    def writer(self):
        return self.ctx.writer

    def body(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, node: ast.stmt) -> None:
        """Translate a statement; errors are located on its line."""
        visitor = getattr(self, "visit_" + type(node).__name__, None)
        if visitor is None:
            raise self.ctx.error("Python statement not supported in a kernel: "
                                 f"{type(node).__name__}", node)
        try:
            visitor(node)
        except TranslationError as error:
            raise error.with_location(self.ctx.source.locate(node)) from None

    def _block(self, header: str, statements: Sequence[ast.stmt]) -> None:
        with self.writer.block(header):
            self.body(statements)

    def _loop_body(self, header: str, statements: Sequence[ast.stmt]) -> None:
        self.ctx.state.loop_depth += 1
        try:
            self._block(header, statements)
        finally:
            self.ctx.state.loop_depth -= 1

    # -- simple statements --------------------------------------------------------------
    def visit_Pass(self, node: ast.Pass) -> None:
        """``pass``: nothing to generate."""

    def visit_Break(self, node: ast.Break) -> None:
        self.writer.line("break;")

    def visit_Continue(self, node: ast.Continue) -> None:
        self.writer.line("continue;")

    def visit_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Constant):  # docstring
            return
        value = self.expressions.value(node.value)
        if isinstance(value, Expr):
            self.writer.line(f"{strip_parens(value.code)};")

    def visit_Return(self, node: ast.Return) -> None:
        if self.ctx.is_kernel:
            if node.value is not None:
                raise self.ctx.error("a kernel does not return a value: write the result "
                                     "into an array", node)
            self.writer.line("return;")
            return
        if node.value is None:
            if self.ctx.return_type is not None:
                raise self.ctx.error("return without a value in a function that returns a "
                                     "value", node)
            self.writer.line("return;")
            return
        value = self.expressions.scalar(node.value, "a scalar return value")
        ty = self.ctx.merge_return(value)
        self.writer.line(f"return {strip_parens(self.ctx.coerce(value, ty))};")

    # -- control structures -------------------------------------------------------------
    def visit_If(self, node: ast.If, keyword: str = "if") -> None:
        condition = self.expressions.scalar(node.test, "a condition")
        header = f"{keyword} ({strip_parens(condition.code)})"
        if keyword == "if":
            self.writer.open(header)
        else:
            self.writer.reopen(header)
        self.body(node.body)
        orelse = node.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            self.visit_If(orelse[0], keyword="else if")
            return
        if orelse:
            self.writer.reopen("else")
            self.body(orelse)
        self.writer.close()

    def visit_While(self, node: ast.While) -> None:
        if node.orelse:
            raise self.ctx.error("while ... else is not supported", node)
        condition = self.expressions.scalar(node.test, "a condition")
        self._loop_body(f"while ({strip_parens(condition.code)})", node.body)

    def visit_For(self, node: ast.For) -> None:
        if node.orelse:
            raise self.ctx.error("for ... else is not supported", node)
        bounds = self._range_arguments(node)
        if not isinstance(node.target, ast.Name):
            raise self.ctx.error("the loop variable must be a plain name", node)
        name = node.target.id
        variable = self.ctx.scope.variable(name)
        if variable is not None and variable.parameter:
            raise self.ctx.error("a parameter cannot be used as a loop variable", node)
        start, stop, step = bounds
        ty, weak = T.unify_all(((b.ty, b.weak) for b in bounds if b is not None),
                               self.ctx.default_float)
        if self.ctx.scope.assign(name, T.INT32 if ty.is_bool else ty, weak):
            self.ctx.mark_changed()
        self.ctx.mark_assigned(name)
        loop_ty = self.ctx.scope.variable(name).ty
        var = c_identifier(name)
        stop_code = self.ctx.coerce(stop, loop_ty)
        hoisted = not self._is_invariant(stop)
        if hoisted:
            # range() evaluates its bound only once: it is stored.
            temporary = self.ctx.temporary("_ug_stop")
            self.writer.open()
            self.writer.line(f"{self.ctx.dialect.ctype(loop_ty)} {temporary} = "
                             f"{strip_parens(stop_code)};")
            stop_code = temporary
        init = f"{var} = {strip_parens(self.ctx.coerce(start, loop_ty))}"
        self._loop_body(self._for_header(init, var, stop_code, step=step, ty=loop_ty, node=node),
                        node.body)
        if hoisted:
            self.writer.close()

    def _range_arguments(self, node: ast.For):
        iterator = node.iter
        callee = self.expressions.value(iterator.func) if isinstance(iterator, ast.Call) else None
        if not (isinstance(callee, StaticValue) and callee.obj is builtins.range):
            raise self.ctx.error("only \"for i in range(...)\" loops are supported",
                                 node)
        if iterator.keywords or not 1 <= len(iterator.args) <= 3:
            raise self.ctx.error("range() expects 1 to 3 arguments", node)
        args = [self.expressions.integer(a, "an integer (bound of range)") for a in iterator.args]
        if len(args) == 1:
            return CExpression("0", T.INT32, weak=True, const=0), args[0], None
        return args[0], args[1], (args[2] if len(args) == 3 else None)

    def _for_header(self, init: str, var: str, stop: str, *, step: Optional[Expr],
                    ty: T.ScalarType, node: ast.AST) -> str:
        if step is None or step.const == 1:
            return f"for ({init}; {var} < {stop}; {var}++)"
        increment = self.ctx.coerce(step, ty)
        if step.is_const:
            if step.const == 0:
                raise self.ctx.error("the step of range() cannot be zero", node)
            comparison = "<" if step.const > 0 else ">"
            return f"for ({init}; {var} {comparison} {stop}; {var} += {increment})"
        return (f"for ({init}; ({increment} > 0) ? ({var} < {stop}) : ({var} > {stop}); "
                f"{var} += {increment})")

    def _is_invariant(self, expr: Expr) -> bool:
        return expr.is_const or (is_identifier(expr.code)
                                 and expr.code in self.ctx.invariant_names)

    # -- affectations ----------------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        first = node.targets[0]
        self.ctx.state.binding_hint = first.id if isinstance(first, ast.Name) else None
        try:
            value = self.expressions.value(node.value)
        finally:
            self.ctx.state.binding_hint = None
        for target in node.targets:
            self._assign(target, value, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not isinstance(node.target, ast.Name):
            raise self.ctx.error("type annotation on an unsupported target", node)
        ty = self.expressions.dtype(node.annotation)
        if self.ctx.scope.annotate(node.target.id, ty):
            self.ctx.mark_changed()
        if node.value is not None:
            self._assign(node.target, self.expressions.value(node.value), node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        target = node.target
        if not isinstance(target, (ast.Name, ast.Subscript)):
            raise self.ctx.error("unsupported target for an augmented assignment", node)
        load = ast.copy_location(ast.Name(target.id, ast.Load()), target) \
            if isinstance(target, ast.Name) else target
        current = self.expressions.scalar(load)
        operand = self.expressions.scalar(node.value)
        op = binary_operator(node.op)
        result = self.operators.binary(op, current, operand)
        if self._compact(op, current, operand, result):
            if isinstance(target, ast.Name) and self.ctx.scope.assign(target.id, result.ty,
                                                                      result.weak):
                self.ctx.mark_changed()
            self._store(target, CExpression(self.ctx.coerce(operand, current.ty), current.ty), op)
            return
        self._store(target, result)

    @staticmethod
    def _compact(op: str, current: Expr, operand: Expr, result: Expr) -> bool:
        """Is ``x op= v`` equivalent to ``x = x op v`` without conversion?"""
        return (op in _COMPACT_OPERATORS and result.ty == current.ty
                and (operand.ty == current.ty or operand.is_const)
                and (op != "/" or current.ty.is_float))

    def _assign(self, target: ast.expr, value: Value, value_node: ast.expr) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            self._unpack(target, value, value_node)
        elif isinstance(target, ast.Name) and isinstance(value, ArrayValue):
            self.ctx.scope.bind_array(target.id, value)
        elif isinstance(value, Expr) and not value.is_void:
            self._store(target, value)
        elif isinstance(value, TupleValue):
            raise self.ctx.error("a tuple cannot be assigned to a single variable "
                                 "(write a, b = ...)", target)
        else:
            raise self.ctx.error("value that cannot be assigned to a variable (only scalars "
                                 "and arrays can)", target)

    def _unpack(self, target: ast.expr, value: Value, value_node: ast.expr) -> None:
        if not isinstance(value, TupleValue):
            raise self.ctx.error("unpacking of a value that is not a tuple", target)
        if len(value.items) != len(target.elts):
            raise self.ctx.error(f"unpacking: {len(target.elts)} targets for "
                                 f"{len(value.items)} values", target)
        items = value.items
        if isinstance(value_node, (ast.Tuple, ast.List)):
            items = self._protect_from_overwrite(target, items)
        for element, item in zip(target.elts, items):
            self._assign(element, item, None)

    def _protect_from_overwrite(self, target: ast.expr, items):
        """``a, b = b, a``: copies to temporaries the values that read a target."""
        targets = {c_identifier(n.id) for n in ast.walk(target) if isinstance(n, ast.Name)}
        protected = []
        for item in items:
            reads_target = set(re.findall(r"[A-Za-z_]\w*", item.code)) & targets
            if item.is_const or not reads_target:
                protected.append(item)
                continue
            temporary = self.ctx.temporary()
            self.writer.line(f"{self.ctx.dialect.ctype(item.ty)} {temporary} = "
                             f"{strip_parens(item.code)};")
            protected.append(CExpression(temporary, item.ty, item.weak))
        return protected

    def _store(self, target: ast.expr, value: Expr, augmented: str = "") -> None:
        if isinstance(target, ast.Name):
            if self.ctx.scope.assign(target.id, value.ty, value.weak):
                self.ctx.mark_changed()
            ty = self.ctx.scope.variable(target.id).ty
            destination = c_identifier(target.id)
            self.ctx.mark_assigned(target.id)
        elif isinstance(target, ast.Subscript):
            element = self.expressions.value(target)
            if not (isinstance(element, Expr) and element.lvalue):
                raise self.ctx.error("this element cannot be modified (constant memory or "
                                     "array dimension)", target)
            ty, destination = element.ty, element.code
        else:
            raise self.ctx.error("unsupported assignment target (only names and "
                                 "array elements)", target)
        self.writer.line(f"{destination} {augmented}= {strip_parens(self.ctx.coerce(value, ty))};")
