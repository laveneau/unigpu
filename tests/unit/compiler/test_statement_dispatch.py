"""The statement translator gives each kind of statement to its visitor (unit: visitors
and context mocked)."""

import ast

import pytest

from unigpu.compiler.statements import StatementTranslator
from unigpu.compiler.translators import Expressions, Statements, StatementVisitor
from unigpu.errors import TranslationError

from ..mocks import mock_of
from .statement_doubles import context, statement


@pytest.fixture
def log():
    return []


@pytest.fixture
def visitor():
    return mock_of(StatementVisitor, node_types=(ast.Pass, ast.Break))


@pytest.fixture
def ctx(log):
    return context(log)


@pytest.fixture
def unit(ctx, visitor):
    return StatementTranslator(ctx, mock_of(Expressions), [visitor])


def test_the_statement_translator_realizes_the_statements():
    assert issubclass(StatementTranslator, Statements)


def test_a_statement_is_translated_by_the_visitor_of_its_kind(unit, visitor):
    node = statement("pass")
    unit.statement(node)
    visitor.visit.assert_called_once_with(node, unit)


def test_a_body_is_translated_statement_by_statement(unit, visitor):
    body = [statement("pass"), statement("break")]
    unit.body(body)
    assert [call.args[0] for call in visitor.visit.call_args_list] == body


def test_a_statement_without_visitor_is_not_supported(unit):
    with pytest.raises(TranslationError, match="not supported in a kernel: Import"):
        unit.statement(statement("import os"))


def test_an_error_is_located_on_its_statement(unit, ctx, visitor):
    node = statement("pass")
    visitor.visit.side_effect = TranslationError("wrong")
    with pytest.raises(TranslationError) as raised:
        unit.statement(node)
    ctx.source.locate.assert_called_once_with(node)
    assert raised.value.location is ctx.source.locate.return_value


def test_a_loop_body_is_translated_one_loop_deeper_in_its_block(unit, ctx, visitor, log):
    visitor.visit.side_effect = lambda node, _: log.append(("depth", ctx.state.loop_depth))
    unit.loop("while (c)", [statement("pass")])
    assert log == [("block", "while (c)"), ("depth", 1), ("end", "while (c)")]
    assert ctx.state.loop_depth == 0


def test_the_loop_depth_is_restored_after_an_error(unit, ctx, visitor):
    visitor.visit.side_effect = TranslationError("wrong")
    with pytest.raises(TranslationError):
        unit.loop("while (c)", [statement("pass")])
    assert ctx.state.loop_depth == 0
