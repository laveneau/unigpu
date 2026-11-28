"""The contexts of a kernel and of a device function alone (unit: collaborators mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import (DeviceFunctionContext, FunctionContext, InferencePass,
                                     KernelContext)
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics import IntrinsicRegistry
from unigpu.compiler.program import Program
from unigpu.compiler.scope import Scope
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, realizes

NODE = ast.Pass()


@pytest.fixture
def program():
    return mock_of(Program, dialect=mock_of(Dialect, default_float=T.FLOAT32),
                   registry=mock_of(IntrinsicRegistry))


def context(program, kind=KernelContext):
    source = mock_of(FunctionSource, param_names=("a", "n"))
    source.error.side_effect = lambda message, node=None: TranslationError(message)
    return kind(source, mock_of(Scope), program)


def test_both_contexts_realize_the_context_of_a_function():
    assert realizes(KernelContext, FunctionContext)
    assert realizes(DeviceFunctionContext, FunctionContext)


def test_the_dialect_and_the_primitives_are_those_of_the_program(program):
    ctx = context(program)
    assert ctx.dialect is program.dialect and ctx.registry is program.registry
    assert ctx.default_float is T.FLOAT32


def test_only_a_kernel_accepts_the_features_of_the_kernel(program):
    kernel, device = context(program), context(program, DeviceFunctionContext)
    assert kernel.is_kernel and not device.is_kernel
    kernel.require_kernel("cuda.shared.array", NODE)
    with pytest.raises(TranslationError, match="can only be used in the kernel itself"):
        device.require_kernel("cuda.shared.array", NODE)


def test_a_pass_starts_with_the_parameters_assigned_and_the_arrays_reset(program):
    ctx = context(program)
    ctx.state.changed = True
    ctx.start_pass()
    assert ctx.state.assigned == {"a", "n"} and not ctx.state.changed
    ctx.scope.start_pass.assert_called_once_with()


def test_a_variable_is_read_after_being_assigned_except_in_a_loop(program):
    ctx = context(program)
    ctx.start_pass()
    with pytest.raises(TranslationError, match="variable 's' used before being defined"):
        ctx.check_defined("s", NODE)
    ctx.state.loop_depth = 1
    ctx.check_defined("s", NODE)
    ctx.state.loop_depth = 0
    ctx.scope.assign.return_value = False
    ctx.assign("s", T.INT32, False)
    ctx.check_defined("s", NODE)


@pytest.mark.parametrize("changed", [True, False])
def test_an_assignment_widens_the_variable_and_gives_its_type(program, changed):
    ctx = context(program)
    ctx.start_pass()
    ctx.scope.assign.return_value = changed
    ctx.scope.type_of.return_value = T.INT64
    assert ctx.assign("s", T.INT32, True) is T.INT64
    ctx.scope.assign.assert_called_once_with("s", T.INT32, True)
    ctx.scope.type_of.assert_called_once_with("s")
    assert ctx.state.changed is changed and "s" in ctx.state.assigned


def test_the_return_type_widens_and_asks_for_one_more_pass(program):
    ctx = context(program, DeviceFunctionContext)
    assert ctx.return_type is None
    assert ctx.merge_return(CExpression("1", T.INT32, weak=True)) is T.INT32 and ctx.state.changed
    ctx.state = InferencePass()
    assert ctx.merge_return(CExpression("x", T.INT32)) is T.INT32 and ctx.state.changed
    ctx.state = InferencePass()
    assert ctx.merge_return(CExpression("y", T.INT32)) is T.INT32 and not ctx.state.changed
    assert ctx.merge_return(CExpression("z", T.FLOAT32)) is T.FLOAT32 and ctx.state.changed


def test_reading_an_untyped_variable_asks_for_one_more_pass(program):
    ctx = context(program)
    ctx.note_untyped_read()
    assert ctx.state.changed


def test_a_helper_is_added_to_the_program_and_noted_once_for_the_function(program):
    ctx = context(program)
    assert ctx.require_helper("_ug_min", "int _ug_min();") == "_ug_min"
    ctx.require_helper("_ug_min", "int _ug_min();")
    assert ctx.state.helpers == ["_ug_min"]
    program.add_helper.assert_called_with("_ug_min", "int _ug_min();")


def test_declarations_temporaries_and_conversions(program):
    ctx = context(program)
    ctx.declare("local float x[4];")
    assert ctx.state.declarations == ["local float x[4];"]
    assert ctx.temporary() != ctx.temporary()
    program.dialect.cast.side_effect = lambda code, ty: f"({ty.name})({code})"
    assert ctx.coerce(CExpression("x", T.INT32), T.FLOAT32) == "(float32)(x)"
    assert ctx.writer is ctx.state.writer


def test_an_error_is_located_by_the_source(program):
    ctx = context(program)
    assert str(ctx.error("wrong", NODE)) == "wrong"
    ctx.source.error.assert_called_once_with("wrong", NODE)
