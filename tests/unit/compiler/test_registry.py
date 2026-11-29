"""The registry of the primitives and the call of a primitive alone (unit: mocks)."""

import ast

import pytest

from unigpu.compiler.context import FunctionContext
from unigpu.compiler.intrinsics.registry import (AttributeIntrinsic, CallSite, Intrinsic,
                                                 IntrinsicCall, IntrinsicRegistry,
                                                 IntrinsicTable, ValueIntrinsic)
from unigpu.compiler.translators import Expressions
from unigpu.errors import TranslationError

from ..mocks import mock_of, realizes


def test_the_table_and_the_call_realize_their_interfaces():
    assert realizes(IntrinsicTable, IntrinsicRegistry) and realizes(IntrinsicCall, CallSite)


def test_a_primitive_is_found_by_the_identity_of_its_object():
    registry, marker = IntrinsicTable(), object()
    intrinsic, attribute = mock_of(Intrinsic), mock_of(AttributeIntrinsic)
    value = mock_of(ValueIntrinsic)
    registry.register(marker, intrinsic)
    registry.register_attribute(marker, attribute)
    registry.register_value(marker, value)
    assert registry.call(marker) is intrinsic and registry.attribute(marker) is attribute
    assert registry.value(marker) is value and registry.value(object()) is None
    assert registry.call(object()) is None and registry.attribute(object()) is None


def call(source="f(a, b)"):
    ctx = mock_of(FunctionContext)
    ctx.error.side_effect = lambda message, node: TranslationError(message)
    node = ast.parse(source, mode="eval").body
    return IntrinsicCall(node, "f", ctx, mock_of(Expressions))


def test_the_arguments_of_the_call():
    site = call("f(a, b, k=c)")
    assert [ast.unparse(a) for a in site.args] == ["a", "b"]
    assert {k: ast.unparse(v) for k, v in site.keyword_args().items()} == {"k": "c"}


def test_the_keyword_arguments_are_named():
    with pytest.raises(TranslationError, match=r"f\(\) does not accept \*\*arguments"):
        call("f(a, **options)").keyword_args()


def test_an_error_is_located_on_the_call():
    site = call()
    assert str(site.error("wrong")) == "wrong"
    site.ctx.error.assert_called_once_with("wrong", site.node)


@pytest.mark.parametrize("source, message", [
    ("f(a, k=b)", r"f\(\) does not accept keyword arguments"),
    ("f(a, b, c)", r"f\(\) expects 1 or 2 argument\(s\), 3 given")])
def test_the_number_of_arguments_is_checked(source, message):
    call("f(a)").expect_arity(1, 2)
    with pytest.raises(TranslationError, match=message):
        call(source).expect_arity(1, 2)


def test_the_arguments_are_read_by_the_translators_of_expressions():
    site = call()
    expressions, (a, b) = site.expressions, site.node.args
    assert site.value(0) is expressions.value.return_value
    expressions.value.assert_called_once_with(a)
    assert site.scalars() == (expressions.scalar.return_value,) * 2
    expressions.scalar.assert_called_with(b, "a scalar value (argument of f)")
    assert site.const_int(1, "a size") is expressions.const_int.return_value
    expressions.const_int.assert_called_once_with(b, "a size")
