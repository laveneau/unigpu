"""Arrays in shared, local and constant memory (unit: the call site, its context, its
dialect, its program and its expressions are mocked)."""

import numpy as np
import pytest

from unigpu import lang
from unigpu.compiler import types as T
from unigpu.compiler.intrinsics import memory
from unigpu.compiler.intrinsics.memory import ArrayDeclaration, ConstantArray
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.program import Program
from unigpu.compiler.values import CExpression, CompileTimeObject, PointerArray
from unigpu.errors import TranslationError

from ...mocks import mock_of
from .site_doubles import context, site

SHARED, LOCAL = T.MemorySpace.SHARED, T.MemorySpace.LOCAL


def declared(text, space=LOCAL, sizes=(4,), dtype=T.FLOAT32, hint=None):
    """Array of the declaration ``text``, the constants of its shape being ``sizes``."""
    call = site(text)
    call.ctx.state.binding_hint = hint
    call.ctx.state.names.unique.side_effect = lambda base: base + "_1"
    call.ctx.dialect.storage_ctype.side_effect = str
    call.ctx.dialect.local_declaration.side_effect = lambda cty, name, n: f"{cty} {name}[{n}];"
    call.ctx.dialect.shared_declaration.side_effect = lambda cty, name, n: f"shared {name}[{n}];"
    call.ctx.dialect.dynamic_shared_view.side_effect = lambda cty: f"(({cty} *)dynamic)"
    call.expressions.dtype.return_value = dtype
    call.expressions.const_int.side_effect = list(sizes)
    return call, ArrayDeclaration(space).lower(call)


def extents(*sizes):
    return tuple(CExpression(str(s), T.INT32, const=s) for s in sizes)


def test_a_local_array_is_declared_at_the_top_of_the_function():
    call, array = declared("local.array(4, float32)")
    assert array == PointerArray("_ug_local_1", T.ContiguousArrayType(T.FLOAT32, 1, LOCAL),
                                 extents(4))
    call.ctx.declare.assert_called_once_with("float32 _ug_local_1[4];  // local.array(4)")


def test_an_array_takes_the_name_of_its_variable():
    _, array = declared("local.array(4, float32)", hint="tile")
    assert array.ptr == "tile_1"


def test_a_shared_array_has_a_shape_and_a_type_given_by_keywords():
    call, array = declared("shared.array(shape=(2, 3), dtype=b)", SHARED, (2, 3), T.BOOL)
    assert array == PointerArray("_ug_shared_1", T.ContiguousArrayType(T.UINT8, 2, SHARED),
                                 extents(2, 3))
    call.ctx.declare.assert_called_once_with("shared _ug_shared_1[6];  // shared.array((2, 3))")
    call.ctx.require_kernel.assert_called_once_with("shared.array()", call.node)


def test_a_shared_array_of_size_zero_is_dynamic():
    call, array = declared("shared.array(0, float32)", SHARED, (0,))
    assert array == PointerArray("((float32 *)dynamic)",
                                 T.ContiguousArrayType(T.FLOAT32, 1, SHARED),
                                 (CExpression("(_ug_dynamic_shared_bytes / 4)", T.INT32),))
    assert call.ctx.state.uses_dynamic_shared is True


@pytest.mark.parametrize("text, sizes, message", [
    ("local.array(0, f)", (0,), r"local.array\(\): the dimensions must be positive: \(0,\)"),
    ("local.array((2, -1), f)", (2, -1), r"must be positive: \(2, -1\)"),
    ("local.array(4)", (4,), r"local.array\(shape, dtype\) expects a shape and a type"),
    ("local.array(4, f, order=c)", (4,), r"unknown argument\(s\) \['order'\]"),
])
def test_a_declaration_needs_a_positive_shape_and_a_type(text, sizes, message):
    with pytest.raises(TranslationError, match=message):
        declared(text, sizes=sizes)


def test_a_constant_array_is_a_copy_of_a_global_array():
    values = np.arange(3.0)
    program = mock_of(Program)
    call = site("const.array_like(table)", (CompileTimeObject(values),),
                context(program=program))
    call.ctx.state.binding_hint = "table"
    assert ConstantArray().lower(call) is program.constant_array.return_value
    program.constant_array.assert_called_once_with(values, "table")
    call.expect_arity.assert_called_once_with(1)


@pytest.mark.parametrize("value", [CompileTimeObject([1, 2]), CExpression("x", T.INT32)])
def test_a_constant_array_is_made_from_a_numpy_array(value):
    with pytest.raises(TranslationError, match=r"expects a global NumPy array"):
        ConstantArray().lower(site("const.array_like(x)", (value,)))


def test_the_memory_primitives_are_registered():
    registry = mock_of(IntrinsicRegistry)
    memory.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert registered[lang.shared.array].space is SHARED
    assert registered[lang.local.array].space is LOCAL
    assert isinstance(registered[lang.const.array_like], ConstantArray)
