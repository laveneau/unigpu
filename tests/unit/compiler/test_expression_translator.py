"""What the expression translator checks of the values of its visitors: scalars,
integers, constants, types and array elements (unit: the visitors and the context
are mocked)."""

import ast

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.expressions import ExpressionTranslator
from unigpu.compiler.translators import ExpressionVisitor
from unigpu.compiler.values import (CExpression, CompileTimeObject, PointerArray, ScalarTuple,
                                    VoidCall)
from unigpu.errors import TranslationError

from ..mocks import mock_of

N = CExpression("n", T.INT32)
X = CExpression("x", T.FLOAT32)
MATRIX = PointerArray("m", T.ContiguousArrayType(T.FLOAT32, 2),
                      (CExpression("m__shape0", T.INT32), CExpression("m__shape1", T.INT32)))


@pytest.fixture
def values():
    """Value of each expression, by its source."""
    return {"n": N, "x": X, "i": CExpression("i + 1", T.INT32), "j": CExpression("j", T.INT64),
            "f()": VoidCall("f()"), "t": ScalarTuple((N, N)), "two": CExpression("2", T.INT32,
                                                                                 const=2),
            "yes": CExpression("1", T.BOOL, const=True)}


@pytest.fixture
def unit(values):
    visitor = mock_of(ExpressionVisitor, node_types=(ast.Name, ast.Call, ast.Attribute))
    visitor.visit.side_effect = lambda node, expressions: values[ast.unparse(node)]
    ctx = mock_of(FunctionContext, default_float=T.FLOAT64)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ExpressionTranslator(ctx, [visitor])


def node(text):
    return ast.parse(text, mode="eval").body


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
    (bool, T.BOOL), (int, T.INT64), (float, T.FLOAT64), (np.float32, T.FLOAT32), ("f4", T.FLOAT32),
])
def test_a_type_is_designated_by_a_python_or_numpy_object(unit, values, obj, ty):
    values["gpu.t"] = CompileTimeObject(obj)
    assert unit.dtype(node("gpu.t")) == ty


@pytest.mark.parametrize("value", [CompileTimeObject(len), CompileTimeObject(None), N])
def test_other_values_are_not_types(unit, values, value):
    values["gpu.t"] = value
    with pytest.raises(TranslationError, match="unknown element type"):
        unit.dtype(node("gpu.t"))


def test_an_element_is_read_in_c_order(unit):
    element = unit.element(MATRIX, node("(i, j)"), None)
    assert element == CExpression("m[(i + 1) * m__shape1 + j]", T.FLOAT32, lvalue=True)


def test_an_element_of_a_vector_has_one_index(unit):
    vector = PointerArray("v", T.ContiguousArrayType(T.FLOAT32, 1, T.MemorySpace.CONSTANT))
    assert unit.element(vector, node("i"), None) == CExpression("v[i + 1]", T.FLOAT32)


@pytest.mark.parametrize("index, message", [
    ("i, 1:2", r"slices \(a\[i:j\]\) are not supported"),
    ("i", r"this array has 2 dimension\(s\): it needs 2 index\(es\), 1 given"),
])
def test_an_element_needs_one_integer_per_dimension(unit, index, message):
    subscript = ast.parse(f"m[{index}]", mode="eval").body
    with pytest.raises(TranslationError, match=message):
        unit.element(MATRIX, subscript.slice, subscript)
