"""What the expression translator checks of the values of its visitors: scalars,
integers, constants, types and array elements (unit: the visitors, the context, the values,
the types and the text functions are mocked)."""

import ast

import numpy as np
import pytest

from unigpu.compiler import expressions
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.translators import ExpressionVisitor, Expressions
from unigpu.compiler.types import MemorySpace
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched
from .value_doubles import (BOOL, FLOAT32, FLOAT64, INT32, INT64, array, array_type, built,
                            expression, patched_types, scalars, static, void)

N = expression("n", INT32)
X = expression("x", FLOAT32)
MATRIX = array("m", array_type(FLOAT32, 2),
               (expression("m__shape0", INT32), expression("m__shape1", INT32)))
NUMPY_TYPES = {np.float32: FLOAT32, "f4": FLOAT32}


def scalar_from_dtype(obj):
    """Scalar type of a NumPy type: ``TypeError`` for other objects."""
    if obj not in NUMPY_TYPES:
        raise TypeError(obj)
    return NUMPY_TYPES[obj]


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The values are mocks, outer parentheses are removed and compound codes enclosed."""
    built(monkeypatch, expressions, CExpression)
    patched_types(monkeypatch, expressions).scalar_from_dtype.side_effect = scalar_from_dtype
    patched(monkeypatch, expressions, "strip_parens",
            side_effect=lambda code: code[1:-1] if code.startswith("(") else code)
    patched(monkeypatch, expressions, "parenthesize",
            side_effect=lambda code: code if code.isidentifier() else f"({code})")


@pytest.fixture
def values():
    """Value of each expression, by its source."""
    return {"n": N, "x": X, "i": expression("i + 1", INT32), "j": expression("j", INT64),
            "f()": void("f()"), "t": scalars((N, N)), "two": expression("2", INT32, const=2),
            "yes": expression("1", BOOL, const=True)}


@pytest.fixture
def unit(values):
    visitor = mock_of(ExpressionVisitor, node_types=(ast.Name, ast.Call, ast.Attribute))
    visitor.visit.side_effect = lambda node, expressions: values[ast.unparse(node)]
    ctx = mock_of(FunctionContext, default_float=FLOAT64)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ExpressionTranslator(ctx, [visitor])


def node(text):
    return ast.parse(text, mode="eval").body


def test_it_translates_the_expressions():
    assert issubclass(ExpressionTranslator, Expressions)


def test_a_scalar_is_an_expression_with_a_value(unit):
    assert unit.scalar(node("x")) is X


@pytest.mark.parametrize("text", ["f()", "t"])
def test_a_scalar_is_expected(unit, text):
    with pytest.raises(TranslationError, match="a condition is expected here"):
        unit.scalar(node(text), "a condition")


def test_an_integer_is_a_scalar_that_is_not_a_float(unit):
    assert unit.integer(node("n")) is N
    with pytest.raises(TranslationError, match=r"an index is expected here \(type found: float32"):
        unit.integer(node("x"), "an index")


def test_a_constant_integer_is_known_at_compile_time(unit):
    assert unit.const_int(node("two"), "a size") == 2


@pytest.mark.parametrize("text", ["n", "yes", "t"])
def test_other_values_are_not_constant_integers(unit, text):
    with pytest.raises(TranslationError, match="a size is expected here"):
        unit.const_int(node(text), "a size")


@pytest.mark.parametrize("obj, ty", [
    (bool, BOOL), (int, INT64), (float, FLOAT64), (np.float32, FLOAT32), ("f4", FLOAT32),
])
def test_a_type_is_designated_by_a_python_or_numpy_object(unit, values, obj, ty):
    values["gpu.t"] = static(obj)
    assert unit.dtype(node("gpu.t")) is ty


@pytest.mark.parametrize("value", [static(len), static(None), N])
def test_other_values_are_not_types(unit, values, value):
    values["gpu.t"] = value
    with pytest.raises(TranslationError, match="unknown element type"):
        unit.dtype(node("gpu.t"))


def test_a_type_that_the_types_reject_is_unknown(unit, values):
    expressions.T.scalar_from_dtype.side_effect = TranslationError("not a scalar type")
    values["gpu.t"] = static("U8")
    with pytest.raises(TranslationError, match="unknown element type"):
        unit.dtype(node("gpu.t"))


def test_an_element_is_read_in_c_order(unit):
    element = unit.element(MATRIX, node("(i, j)"), None)
    assert element == expression("m[(i + 1) * m__shape1 + j]", FLOAT32, lvalue=True)


def test_an_element_of_a_read_only_vector_has_one_index_and_is_not_assignable(unit):
    vector = array("v", array_type(FLOAT32, 1, MemorySpace.CONSTANT))
    assert unit.element(vector, node("i"), None) == expression("v[i + 1]", FLOAT32)


@pytest.mark.parametrize("index, message", [
    ("i, 1:2", r"slices \(a\[i:j\]\) are not supported"),
    ("i", r"this array has 2 dimension\(s\): it needs 2 index\(es\), 1 given"),
])
def test_an_element_needs_one_integer_per_dimension(unit, index, message):
    subscript = ast.parse(f"m[{index}]", mode="eval").body
    with pytest.raises(TranslationError, match=message):
        unit.element(MATRIX, subscript.slice, subscript)
