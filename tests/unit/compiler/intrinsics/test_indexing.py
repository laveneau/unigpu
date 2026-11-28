"""Thread positions (unit: the call site, its context, its dialect, the primitives of the
language, the values and the types are mocked)."""

import ast
from types import SimpleNamespace

import pytest

from unigpu.compiler.intrinsics import indexing
from unigpu.compiler.intrinsics.indexing import GeometryAttribute, GridFunction
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.values import CExpression, ScalarTuple
from unigpu.errors import TranslationError
from unigpu.lang.runtime import Geometry
from unigpu.lang.stubs import GeometryStub

from ...mocks import mock_of
from ..value_doubles import INT32, built, expression, patched_types
from .site_doubles import context, site

THREAD_IDX = mock_of(GeometryStub, kind=Geometry.THREAD_IDX)


@pytest.fixture(autouse=True)
def values(monkeypatch):
    """The values built and the types are mocks."""
    patched_types(monkeypatch, indexing)
    return built(monkeypatch, indexing, CExpression, ScalarTuple)


def attribute(text):
    ctx = context()
    ctx.dialect.geometry.side_effect = lambda kind, axis: f"{kind.value}[{axis}]"
    return GeometryAttribute().lower_attribute(THREAD_IDX, ctx, ast.parse(text, mode="eval").body)


@pytest.mark.parametrize("text, axis", [("t.x", 0), ("t.y", 1), ("t.z", 2)])
def test_a_component_of_the_geometry_is_an_axis(text, axis):
    assert attribute(text) == expression(f"threadIdx[{axis}]", INT32)


def test_the_geometry_has_three_components():
    with pytest.raises(TranslationError, match="only has the components x, y and z"):
        attribute("t.w")


def grid(ndim):
    call = site("grid(n)")
    call.const_int.return_value = ndim
    return GridFunction(lambda dialect, axis: f"id({axis})").lower(call)


def test_a_grid_of_one_dimension_is_an_integer():
    assert grid(1) == expression("id(0)", INT32)


def test_a_grid_of_several_dimensions_is_a_tuple(values):
    assert grid(3).items == tuple(expression(f"id({a})", INT32) for a in range(3))
    values[1].assert_called_once()


@pytest.mark.parametrize("ndim", [0, 4])
def test_a_grid_has_one_to_three_dimensions(ndim):
    with pytest.raises(TranslationError, match=r"grid\(\): the number of dimensions must be"):
        grid(ndim)


def test_the_positions_are_registered(monkeypatch):
    primitives = SimpleNamespace(threadIdx="t", blockIdx="b", blockDim="d", gridDim="g",
                                 grid="grid", gridsize="gridsize")
    monkeypatch.setattr(indexing, "lang", primitives)
    registry = mock_of(IntrinsicRegistry)
    indexing.register(registry)
    attributes = {c.args[0] for c in registry.register_attribute.call_args_list}
    assert attributes == {"t", "b", "d", "g"}
    functions = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    call = site("grid(1)")
    call.const_int.return_value = 1
    call.ctx.dialect.global_index.return_value = "index"
    call.ctx.dialect.global_size.return_value = "size"
    assert functions["grid"].lower(call).code == "index"
    assert functions["gridsize"].lower(call).code == "size"
