"""Conversion of a value to a scalar type (unit: the dialect, the values and the types are
mocked)."""

import pytest

from unigpu.compiler.coerce import coerce, python_value
from unigpu.compiler.dialects.base import Dialect

from ..mocks import mock_of
from .value_doubles import BOOL, FLOAT32, INT32, expression


@pytest.fixture
def dialect():
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"{value!r}:{ty}"
    dialect.cast.side_effect = lambda code, ty: f"(({ty})({code}))"
    return dialect


def test_a_constant_is_rewritten_in_the_type(dialect):
    assert coerce(expression("2", INT32, const=2), FLOAT32, dialect) == "2.0:float32"


def test_an_expression_of_the_type_is_kept(dialect):
    assert coerce(expression("x", FLOAT32), FLOAT32, dialect) == "x"


def test_another_expression_is_cast(dialect):
    assert coerce(expression("x", INT32), FLOAT32, dialect) == "((float32)(x))"


@pytest.mark.parametrize("value, ty, expected", [(1, BOOL, True), (2.7, INT32, 2),
                                                 (3, FLOAT32, 3.0)])
def test_a_python_constant_takes_the_kind_of_the_type(value, ty, expected):
    converted = python_value(value, ty)
    assert converted == expected and type(converted) is type(expected)
