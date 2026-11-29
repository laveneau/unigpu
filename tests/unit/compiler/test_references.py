"""Constants, names and attributes (unit: the context, its scope, its source, its
dialect, its registry, the expressions, the values, the types and the C names are mocked)."""

import ast
import math

import numpy as np
import pytest

from unigpu.compiler import references
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics.registry import (AttributeIntrinsic, IntrinsicRegistry,
                                                 ValueIntrinsic)
from unigpu.compiler.references import ReferenceVisitor
from unigpu.compiler.scope import Scope, Variable
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.translators import ExpressionVisitor, Expressions
from unigpu.compiler.values import CExpression, CompileTimeObject, ScalarTuple
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched
from .value_doubles import (BOOL, BY_NAME, FLOAT32, INT16, INT32, INT64, array, array_type, built,
                            expression, patched_types, static)

MISSING = object()
SHAPE = (expression("a__shape0", INT32), expression("a__shape1", INT32))
MATRIX = array("a", array_type(FLOAT32, 2), SHAPE)


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The values built, the types and the C names are mocks; the C name of a variable is its
    Python name."""
    built(monkeypatch, references, CExpression, CompileTimeObject, ScalarTuple)
    patched(monkeypatch, references, "c_identifier", side_effect=lambda name: name)
    types = patched_types(monkeypatch, references)
    types.scalar_from_dtype.side_effect = lambda dtype: BY_NAME[dtype.name]
    return types


@pytest.fixture
def ctx():
    dialect = mock_of(Dialect)
    dialect.literal.side_effect = lambda value, ty: f"{value}:{ty}"
    source = mock_of(FunctionSource, assigned_names=frozenset({"later"}))
    source.lookup.side_effect = lambda name: {"N": 7, "math": math}.get(name, MISSING)
    source.is_missing.side_effect = lambda value: value is MISSING
    scope = mock_of(Scope)
    scope.array.return_value = None
    scope.variable.return_value = None
    registry = mock_of(IntrinsicRegistry)
    registry.attribute.return_value = None
    registry.value.return_value = None
    ctx = mock_of(FunctionContext, dialect=dialect, source=source, scope=scope,
                  registry=registry, default_float=FLOAT32)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ctx


@pytest.fixture
def unit(ctx):
    return ReferenceVisitor(ctx)


@pytest.fixture
def expressions():
    return mock_of(Expressions)


def visit(unit, text, expressions):
    return unit.visit(ast.parse(text, mode="eval").body, expressions)


def literal(value, ty, weak=True):
    return expression(f"{value}:{ty}", ty, weak, const=value)


def test_the_references_are_visited():
    assert issubclass(ReferenceVisitor, ExpressionVisitor)


def test_a_string_is_known_at_compile_time(unit, expressions):
    assert visit(unit, "'x'", expressions).obj == "x"


def test_a_number_is_a_literal(unit, expressions):
    assert visit(unit, "2.5", expressions) == literal(2.5, FLOAT32)


@pytest.mark.parametrize("text", ["None", "1j", "b'x'"])
def test_other_constants_are_not_supported(unit, expressions, text):
    with pytest.raises(TranslationError, match="constant not supported in a kernel"):
        visit(unit, text, expressions)


@pytest.mark.parametrize("obj, value", [
    (True, literal(True, BOOL)), (np.bool_(False), literal(False, BOOL)),
    (3, literal(3, INT32)), (2 ** 40, literal(2 ** 40, INT64)),
    (-2 ** 31, literal(-2 ** 31, INT32)),
    (1.5, literal(1.5, FLOAT32)), (np.int16(4), literal(4, INT16, weak=False)),
])
def test_a_python_object_is_classified(unit, obj, value):
    assert unit.classify(obj) == value


def test_another_object_is_known_at_compile_time(unit):
    assert unit.classify(len).obj is len


def test_a_name_may_be_an_array(unit, ctx, expressions):
    ctx.scope.array.return_value = MATRIX
    assert visit(unit, "a", expressions) is MATRIX


@pytest.mark.parametrize("weak, fixed, expected", [(True, False, True), (True, True, False),
                                                   (False, False, False)])
def test_a_name_may_be_a_variable(unit, ctx, expressions, weak, fixed, expected):
    ctx.scope.variable.return_value = mock_of(Variable, ty=INT64, weak=weak, fixed=fixed)
    assert visit(unit, "x", expressions) == expression("x", INT64, expected, lvalue=True)
    references.c_identifier.assert_called_once_with("x")
    assert ctx.check_defined.call_args.args[0] == "x"


def test_a_name_assigned_later_is_not_typed_yet(unit, ctx, expressions):
    assert visit(unit, "later", expressions) == expression("later", INT32, weak=True)
    ctx.note_untyped_read.assert_called_once_with()


def test_another_name_is_a_global(unit, expressions):
    assert visit(unit, "N", expressions) == literal(7, INT32)


def test_an_unknown_name_is_an_error(unit, expressions):
    with pytest.raises(TranslationError, match="unknown name: 'nowhere'"):
        visit(unit, "nowhere", expressions)


def test_an_attribute_of_an_object_is_read(unit, expressions):
    expressions.value.return_value = static(math)
    assert visit(unit, "math.pi", expressions) == literal(math.pi, FLOAT32)


def test_an_unknown_attribute_is_an_error(unit, expressions):
    expressions.value.return_value = static(math)
    with pytest.raises(TranslationError, match="unknown attribute: nothing"):
        visit(unit, "math.nothing", expressions)


def test_an_intrinsic_attribute_is_lowered_by_its_handler(unit, ctx, expressions):
    handler = mock_of(AttributeIntrinsic)
    ctx.registry.attribute.return_value = handler
    expressions.value.return_value = static(math)
    assert visit(unit, "math.x", expressions) is handler.lower_attribute.return_value
    obj, context, node = handler.lower_attribute.call_args.args
    assert (obj, context, node.attr) == (math, ctx, "x")


@pytest.mark.parametrize("text, obj", [("N", 7), ("math.pi", math.pi)])
def test_an_intrinsic_value_is_lowered_by_its_handler(unit, ctx, expressions, text, obj):
    handler = mock_of(ValueIntrinsic)
    ctx.registry.value.side_effect = lambda value: handler if value == obj else None
    expressions.value.return_value = static(math)
    assert visit(unit, text, expressions) is handler.lower_value.return_value
    context, node = handler.lower_value.call_args.args
    assert context is ctx and ast.unparse(node) == text


def test_a_scalar_has_no_attribute(unit, expressions):
    expressions.value.return_value = expression("v", INT32)
    with pytest.raises(TranslationError, match=r"unsupported attribute: \.real"):
        visit(unit, "v.real", expressions)


def test_an_array_has_a_shape_and_a_rank(unit, expressions):
    expressions.value.return_value = MATRIX
    assert visit(unit, "a.shape", expressions).items == SHAPE
    assert visit(unit, "a.ndim", expressions) == expression("2", INT32, const=2)


def test_the_size_of_an_array_is_the_product_of_its_extents(unit, expressions):
    expressions.value.return_value = MATRIX
    assert visit(unit, "a.size", expressions) == \
        expression("(a__shape0 * a__shape1)", INT32)


def test_the_size_of_a_vector_is_its_extent(unit, expressions):
    expressions.value.return_value = array("v", array_type(FLOAT32, 1), SHAPE[:1])
    assert visit(unit, "v.size", expressions) is SHAPE[0]


def test_the_size_of_an_array_of_constant_extents_is_constant(unit, expressions):
    shape = (expression("2", INT32, const=2), expression("3", INT32, const=3))
    expressions.value.return_value = array("s", array_type(FLOAT32, 2), shape)
    assert visit(unit, "s.size", expressions) == expression("6", INT32, const=6)


def test_other_array_attributes_are_not_supported(unit, expressions):
    expressions.value.return_value = MATRIX
    with pytest.raises(TranslationError, match=r"\.dtype \(available: shape, size, ndim\)"):
        visit(unit, "a.dtype", expressions)
