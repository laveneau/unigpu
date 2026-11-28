"""Statements without a body (unit: the context, the expressions, the values and the removal of
the parentheses are mocked)."""

import pytest

from unigpu.compiler import simple_statements
from unigpu.compiler.simple_statements import SimpleStatementVisitor
from unigpu.compiler.translators import StatementVisitor
from unigpu.errors import TranslationError

from ..mocks import patched
from .statement_doubles import context, statement, statements
from .value_doubles import INT32, INT64, expression, static, void


@pytest.fixture(autouse=True)
def strip_parens(monkeypatch):
    """The parentheses around a statement are removed."""
    return patched(monkeypatch, simple_statements, "strip_parens",
                   side_effect=lambda code: code[1:-1] if code.startswith("(") else code)


@pytest.fixture
def log():
    return []


def translate(text, log, values=None, **attributes):
    ctx = context(log, **attributes)
    SimpleStatementVisitor(ctx).visit(statement(text), statements(log, values))
    return ctx


def test_the_simple_statements_are_visited():
    assert issubclass(SimpleStatementVisitor, StatementVisitor)


@pytest.mark.parametrize("text, lines", [
    ("pass", []),
    ("break", [("line", "break;")]),
    ("continue", [("line", "continue;")]),
    ("'docstring'", []),
    ("f(x)", [("line", "f(x);")]),
])
def test_a_simple_statement_writes_its_line(text, lines, log):
    translate(text, log)
    assert log == lines


def test_a_call_without_value_is_a_statement(log):
    translate("syncthreads()", log, {"syncthreads()": void("barrier(CLK_LOCAL_MEM_FENCE)")})
    assert log == [("line", "barrier(CLK_LOCAL_MEM_FENCE);")]


def test_an_expression_that_is_not_scalar_writes_nothing(log):
    translate("f", log, {"f": static(len)})
    assert log == []


@pytest.mark.parametrize("is_kernel, return_type", [(True, None), (False, None)])
def test_a_return_without_value(is_kernel, return_type, log):
    translate("return", log, is_kernel=is_kernel, return_type=return_type)
    assert log == [("line", "return;")]


def test_a_kernel_does_not_return_a_value(log):
    with pytest.raises(TranslationError, match="a kernel does not return a value"):
        translate("return x", log, is_kernel=True)


def test_a_function_returning_a_value_always_returns_one(log):
    with pytest.raises(TranslationError, match="return without a value"):
        translate("return", log, is_kernel=False, return_type=INT32)


def test_a_returned_value_has_the_return_type(log):
    ctx = context(log, is_kernel=False)
    ctx.merge_return.return_value = INT64
    x = expression("x", INT32)
    SimpleStatementVisitor(ctx).visit(statement("return x"), statements(log, {"x": x}))
    ctx.merge_return.assert_called_once_with(x)
    assert log == [("line", "return int64(x);")]
