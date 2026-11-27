"""Interfaces of the translators and their assembly for a pass (unit: collaborators mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.intrinsics import IntrinsicRegistry
from unigpu.compiler.operators import OperatorLowering
from unigpu.compiler.program import ProgramBuilder
from unigpu.compiler.statements import StatementTranslator
from unigpu.compiler.passes import translators_of
from unigpu.compiler.translators import Expressions, PassTranslators, Statements

from ..mocks import function_of, mock_of


def empty_kernel(a):
    pass


def test_the_translators_realize_their_interfaces():
    assert issubclass(ExpressionTranslator, Expressions)
    assert issubclass(StatementTranslator, Statements)


def test_a_pass_has_its_translators_of_statements_expressions_and_operators():
    ctx = mock_of(FunctionContext, dialect=OpenCLDialect())
    statements = translators_of(ctx)
    assert isinstance(statements, StatementTranslator) and statements.ctx is ctx
    assert isinstance(statements.expressions, ExpressionTranslator)
    assert isinstance(statements.operators, OperatorLowering)
    assert statements.expressions.operators is statements.operators
    assert statements.expressions.ctx is ctx and statements.operators.ctx is ctx


@pytest.fixture
def translators():
    return function_of(PassTranslators)


def test_each_pass_translates_the_body_with_the_translators_it_is_given(translators):
    builder = ProgramBuilder(OpenCLDialect(), mock_of(IntrinsicRegistry), translators)
    builder.translate_kernel(empty_kernel, [T.INT32])
    (ctx,), _ = translators.call_args
    assert isinstance(ctx, FunctionContext) and ctx.registry is builder.registry
    (body,), _ = translators.return_value.body.call_args
    assert [type(statement) for statement in body] == [ast.Pass]
