"""Conditions and conditional loops (unit: the context, the statements and the removal of the
parentheses are mocked)."""

import pytest

from unigpu.compiler import conditions
from unigpu.compiler.conditions import ConditionVisitor
from unigpu.compiler.translators import StatementVisitor
from unigpu.errors import TranslationError

from ..mocks import patched
from .statement_doubles import context, statement, statements


@pytest.fixture(autouse=True)
def strip_parens(monkeypatch):
    """The parentheses around a condition are removed."""
    return patched(monkeypatch, conditions, "strip_parens",
                   side_effect=lambda code: code[1:-1] if code.startswith("(") else code)


@pytest.fixture
def log():
    return []


def translate(text, log):
    translator = statements(log)
    ConditionVisitor(context(log)).visit(statement(text), translator)
    return translator


def test_the_conditions_are_visited():
    assert issubclass(ConditionVisitor, StatementVisitor)


def test_an_if_opens_a_block_around_its_body(log):
    translate("if a > 0:\n    x = 1", log)
    assert log == [("open", "if (a > 0)"), ("body", "x = 1"), ("close", None)]


def test_an_else_reopens_the_block(log):
    translate("if a:\n    x = 1\nelse:\n    x = 2", log)
    assert log == [("open", "if (a)"), ("body", "x = 1"), ("reopen", "else"),
                   ("body", "x = 2"), ("close", None)]


def test_an_elif_chain_stays_flat(log):
    translate("if a:\n    x = 1\nelif b:\n    x = 2\nelif c:\n    x = 3\nelse:\n    x = 4", log)
    assert log == [("open", "if (a)"), ("body", "x = 1"),
                   ("reopen", "else if (b)"), ("body", "x = 2"),
                   ("reopen", "else if (c)"), ("body", "x = 3"),
                   ("reopen", "else"), ("body", "x = 4"), ("close", None)]


def test_an_else_holding_more_than_an_if_is_a_plain_else(log):
    translate("if a:\n    x = 1\nelse:\n    if b:\n        x = 2\n    x = 3", log)
    assert log[2:] == [("reopen", "else"), ("body", "if b:\n    x = 2; x = 3"), ("close", None)]


def test_the_condition_is_a_scalar(log):
    translator = translate("while a:\n    pass", log)
    node = translator.expressions.scalar.call_args.args[0]
    assert node.id == "a" and translator.expressions.scalar.call_args.args[1] == "a condition"


def test_a_while_is_a_loop(log):
    translate("while a < b:\n    x = 1", log)
    assert log == [("loop", "while (a < b)", "x = 1")]


def test_a_while_has_no_else(log):
    with pytest.raises(TranslationError, match=r"while \.\.\. else is not supported"):
        translate("while a:\n    pass\nelse:\n    pass", log)
