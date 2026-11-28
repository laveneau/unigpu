"""Constants, names and attributes (unit: the context, its scope, its source, its
dialect, its registry and the expressions are mocked)."""

import ast
import math

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics.registry import AttributeIntrinsic, IntrinsicRegistry
from unigpu.compiler.references import ReferenceVisitor
from unigpu.compiler.scope import Scope, Variable
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.translators import ExpressionVisitor, Expressions
from unigpu.compiler.values import CExpression, CompileTimeObject, PointerArray, ScalarTuple
from unigpu.errors import TranslationError

from ..mocks import mock_of

MISSING = object()
SHAPE = (CExpression("a__shape0", T.INT32), CExpression("a__shape1", T.INT32))
MATRIX = PointerArray("a", T.ContiguousArrayType(T.FLOAT32, 2), SHAPE)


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
    ctx = mock_of(FunctionContext, dialect=dialect, source=source, scope=scope,
                  registry=registry, default_float=T.FLOAT32)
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
    return CExpression(f"{value}:{ty}", ty, weak, const=value)


def test_the_references_are_visited():
    assert issubclass(ReferenceVisitor, ExpressionVisitor)


def test_a_string_is_known_at_compile_time(unit, expressions):
    assert visit(unit, "'x'", expressions) == CompileTimeObject("x")


def test_a_number_is_a_literal(unit, expressions):
    assert visit(unit, "2.5", expressions) == literal(2.5, T.FLOAT32)


@pytest.mark.parametrize("text", ["None", "1j", "b'x'"])
def test_other_constants_are_not_supported(unit, expressions, text):
    with pytest.raises(TranslationError, match="constant not supported in a kernel"):
        visit(unit, text, expressions)


@pytest.mark.parametrize("obj, value", [
    (True, literal(True, T.BOOL)), (np.bool_(False), literal(False, T.BOOL)),
    (3, literal(3, T.INT32)), (2 ** 40, literal(2 ** 40, T.INT64)),
    (1.5, literal(1.5, T.FLOAT32)), (np.int16(4), literal(4, T.INT16, weak=False)),
    (len, CompileTimeObject(len)),
])
def test_a_python_object_is_classified(unit, obj, value):
    assert unit.classify(obj) == value


def test_a_name_may_be_an_array(unit, ctx, expressions):
    ctx.scope.array.return_value = MATRIX
    assert visit(unit, "a", expressions) is MATRIX


@pytest.mark.parametrize("weak, fixed, expected", [(True, False, True), (True, True, False),
                                                   (False, False, False)])
def test_a_name_may_be_a_variable(unit, ctx, expressions, weak, fixed, expected):
    ctx.scope.variable.return_value = mock_of(Variable, ty=T.INT64, weak=weak, fixed=fixed)
    assert visit(unit, "x", expressions) == CExpression("x", T.INT64, expected, lvalue=True)
    assert ctx.check_defined.call_args.args[0] == "x"


def test_a_name_assigned_later_is_not_typed_yet(unit, ctx, expressions):
    assert visit(unit, "later", expressions) == CExpression("later", T.INT32, weak=True)
    ctx.note_untyped_read.assert_called_once_with()


def test_another_name_is_a_global(unit, expressions):
    assert visit(unit, "N", expressions) == literal(7, T.INT32)


def test_an_unknown_name_is_an_error(unit, expressions):
    with pytest.raises(TranslationError, match="unknown name: 'nowhere'"):
        visit(unit, "nowhere", expressions)


def test_an_attribute_of_an_object_is_read(unit, expressions):
    expressions.value.return_value = CompileTimeObject(math)
    assert visit(unit, "math.pi", expressions) == literal(math.pi, T.FLOAT32)


def test_an_unknown_attribute_is_an_error(unit, expressions):
    expressions.value.return_value = CompileTimeObject(math)
    with pytest.raises(TranslationError, match="unknown attribute: nothing"):
        visit(unit, "math.nothing", expressions)


def test_an_intrinsic_attribute_is_lowered_by_its_handler(unit, ctx, expressions):
    handler = mock_of(AttributeIntrinsic)
    ctx.registry.attribute.return_value = handler
    expressions.value.return_value = CompileTimeObject(math)
    assert visit(unit, "math.x", expressions) is handler.lower_attribute.return_value
    obj, context, node = handler.lower_attribute.call_args.args
    assert (obj, context, node.attr) == (math, ctx, "x")


def test_a_scalar_has_no_attribute(unit, expressions):
    expressions.value.return_value = CExpression("v", T.INT32)
    with pytest.raises(TranslationError, match=r"unsupported attribute: \.real"):
        visit(unit, "v.real", expressions)


def test_an_array_has_a_shape_and_a_rank(unit, expressions):
    expressions.value.return_value = MATRIX
    assert visit(unit, "a.shape", expressions) == ScalarTuple(SHAPE)
    assert visit(unit, "a.ndim", expressions) == CExpression("2", T.INT32, const=2)


def test_the_size_of_an_array_is_the_product_of_its_extents(unit, expressions):
    expressions.value.return_value = MATRIX
    assert visit(unit, "a.size", expressions) == \
        CExpression("(a__shape0 * a__shape1)", T.INT32)


def test_the_size_of_a_vector_is_its_extent(unit, expressions):
    expressions.value.return_value = PointerArray("v", T.ContiguousArrayType(T.FLOAT32, 1),
                                                  SHAPE[:1])
    assert visit(unit, "v.size", expressions) is SHAPE[0]


def test_the_size_of_an_array_of_constant_extents_is_constant(unit, expressions):
    shape = (CExpression("2", T.INT32, const=2), CExpression("3", T.INT32, const=3))
    expressions.value.return_value = PointerArray("s", T.ContiguousArrayType(T.FLOAT32, 2), shape)
    assert visit(unit, "s.size", expressions) == CExpression("6", T.INT32, const=6)


def test_other_array_attributes_are_not_supported(unit, expressions):
    expressions.value.return_value = MATRIX
    with pytest.raises(TranslationError, match=r"\.dtype \(available: shape, size, ndim\)"):
        visit(unit, "a.dtype", expressions)
