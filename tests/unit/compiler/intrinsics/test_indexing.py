"""Thread positions (unit: the call site, its context and its dialect are mocked)."""

import ast

import pytest

from unigpu import lang
from unigpu.compiler import types as T
from unigpu.compiler.intrinsics import indexing
from unigpu.compiler.intrinsics.indexing import GeometryAttribute, GridFunction
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.values import CExpression, ScalarTuple
from unigpu.errors import TranslationError

from ...mocks import mock_of
from .site_doubles import context, site


def attribute(text):
    ctx = context()
    ctx.dialect.geometry.side_effect = lambda kind, axis: f"{kind}[{axis}]"
    return GeometryAttribute().lower_attribute(lang.threadIdx, ctx,
                                               ast.parse(text, mode="eval").body)


@pytest.mark.parametrize("text, axis", [("t.x", 0), ("t.y", 1), ("t.z", 2)])
def test_a_component_of_the_geometry_is_an_axis(text, axis):
    assert attribute(text) == CExpression(f"{lang.threadIdx.kind}[{axis}]", T.INT32)


def test_the_geometry_has_three_components():
    with pytest.raises(TranslationError, match="only has the components x, y and z"):
        attribute("t.w")


def grid(ndim):
    call = site("grid(n)")
    call.const_int.return_value = ndim
    return GridFunction(lambda dialect, axis: f"id({axis})").lower(call)


def test_a_grid_of_one_dimension_is_an_integer():
    assert grid(1) == CExpression("id(0)", T.INT32)


def test_a_grid_of_several_dimensions_is_a_tuple():
    assert grid(3) == ScalarTuple(tuple(CExpression(f"id({a})", T.INT32) for a in range(3)))


@pytest.mark.parametrize("ndim", [0, 4])
def test_a_grid_has_one_to_three_dimensions(ndim):
    with pytest.raises(TranslationError, match=r"grid\(\): the number of dimensions must be"):
        grid(ndim)


def test_the_positions_are_registered():
    registry = mock_of(IntrinsicRegistry)
    indexing.register(registry)
    attributes = {c.args[0] for c in registry.register_attribute.call_args_list}
    assert attributes == {lang.threadIdx, lang.blockIdx, lang.blockDim, lang.gridDim}
    functions = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    call = site("grid(1)")
    call.const_int.return_value = 1
    call.ctx.dialect.global_index.return_value = "index"
    call.ctx.dialect.global_size.return_value = "size"
    assert functions[lang.grid].lower(call).code == "index"
    assert functions[lang.gridsize].lower(call).code == "size"
