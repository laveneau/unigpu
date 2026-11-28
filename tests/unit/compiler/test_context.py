"""The contexts of a kernel and of a device function alone (unit: collaborators, pass states,
values, types and conversions mocked)."""

import ast

import pytest

from unigpu.compiler import context as module
from unigpu.compiler.context import (DeviceFunctionContext, FunctionContext, InferencePass,
                                     KernelContext, PassState)
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics import IntrinsicRegistry
from unigpu.compiler.naming import UniqueNames
from unigpu.compiler.program import Program
from unigpu.compiler.scope import Scope
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.writer import CodeWriter
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched, realizes
from .value_doubles import FLOAT32, INT32, INT64, expression

NODE = ast.Pass()


def pass_state(assigned=()):
    """Mock of the state of a pass, whose lists and sets are real."""
    return mock_of(PassState, writer=mock_of(CodeWriter), declarations=[], helpers=[],
                   callees=[], names=mock_of(UniqueNames), changed=False, assigned=set(assigned),
                   loop_depth=0)


@pytest.fixture(autouse=True)
def states(monkeypatch):
    """The states of the passes are mocks."""
    return patched(monkeypatch, module, "InferencePass",
                   side_effect=lambda assigned=(): pass_state(assigned))


@pytest.fixture
def program():
    return mock_of(Program, dialect=mock_of(Dialect, default_float=FLOAT32),
                   registry=mock_of(IntrinsicRegistry))


def context(program, kind=KernelContext):
    source = mock_of(FunctionSource, param_names=("a", "n"))
    source.error.side_effect = lambda message, node=None: TranslationError(message)
    return kind(source, mock_of(Scope), program)


def test_both_contexts_realize_the_context_of_a_function():
    assert realizes(KernelContext, FunctionContext)
    assert realizes(DeviceFunctionContext, FunctionContext)
    assert realizes(InferencePass, PassState)


def test_a_pass_state_starts_empty_with_a_new_writer_and_new_names(monkeypatch):
    writer = patched(monkeypatch, module, "IndentedWriter")
    names = patched(monkeypatch, module, "NameCounter")
    state = InferencePass(assigned={"a"})
    assert (state.writer, state.names) == (writer.return_value, names.return_value)
    assert (state.declarations, state.helpers, state.callees, state.assigned) == \
        ([], [], [], {"a"})
    assert not (state.changed or state.uses_dynamic_shared or state.uses_sync_counter)
    assert (state.binding_hint, state.loop_depth) == (None, 0)


def test_the_dialect_and_the_primitives_are_those_of_the_program(program, states):
    ctx = context(program)
    assert ctx.dialect is program.dialect and ctx.registry is program.registry
    assert ctx.default_float is FLOAT32
    states.assert_called_once_with()


def test_only_a_kernel_accepts_the_features_of_the_kernel(program):
    kernel, device = context(program), context(program, DeviceFunctionContext)
    assert kernel.is_kernel and not device.is_kernel
    kernel.require_kernel("cuda.shared.array", NODE)
    with pytest.raises(TranslationError, match="can only be used in the kernel itself"):
        device.require_kernel("cuda.shared.array", NODE)


def test_a_pass_starts_with_the_parameters_assigned(program, states):
    ctx = context(program)
    ctx.start_pass()
    states.assert_called_with(assigned={"a", "n"})
    assert ctx.state.assigned == {"a", "n"}
    ctx.scope.start_pass.assert_called_once_with()


def test_a_variable_is_read_after_being_assigned_except_in_a_loop(program):
    ctx = context(program)
    with pytest.raises(TranslationError, match="variable 's' used before being defined"):
        ctx.check_defined("s", NODE)
    ctx.state.loop_depth = 1
    ctx.check_defined("s", NODE)
    ctx.state.loop_depth = 0
    ctx.scope.assign.return_value = False
    ctx.assign("s", INT32, False)
    ctx.check_defined("s", NODE)


@pytest.mark.parametrize("changed", [True, False])
def test_an_assignment_widens_the_variable_and_gives_its_type(program, changed):
    ctx = context(program)
    ctx.scope.assign.return_value = changed
    ctx.scope.type_of.return_value = INT64
    assert ctx.assign("s", INT32, True) is INT64
    ctx.scope.assign.assert_called_once_with("s", INT32, True)
    ctx.scope.type_of.assert_called_once_with("s")
    assert ctx.state.changed is changed and "s" in ctx.state.assigned


def test_the_first_return_gives_the_return_type(program):
    ctx = context(program, DeviceFunctionContext)
    assert ctx.return_type is None
    assert ctx.merge_return(expression("1", INT32, weak=True)) is INT32 and ctx.state.changed


@pytest.mark.parametrize("merged, changed", [((INT32, True), False), ((INT32, False), True),
                                             ((FLOAT32, True), True)])
def test_the_return_type_widens_and_asks_for_one_more_pass(monkeypatch, program, merged,
                                                           changed):
    unify = patched(monkeypatch, module, "unify", return_value=merged)
    ctx = context(program, DeviceFunctionContext)
    ctx.merge_return(expression("1", INT32, weak=True))
    ctx.state = pass_state()
    assert ctx.merge_return(expression("x", INT64)) is merged[0]
    unify.assert_called_once_with((INT32, True), (INT64, False), FLOAT32)
    assert ctx.state.changed is changed and ctx.return_type is merged[0]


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


def test_declarations_and_temporaries(program):
    ctx = context(program)
    ctx.declare("local float x[4];")
    assert ctx.state.declarations == ["local float x[4];"]
    assert ctx.temporary("_ug_s") is ctx.state.names.unique.return_value
    ctx.state.names.unique.assert_called_once_with("_ug_s")
    assert ctx.writer is ctx.state.writer


def test_a_conversion_is_done_in_the_dialect(monkeypatch, program):
    coerce = patched(monkeypatch, module, "coerce")
    ctx, x = context(program), expression("x", INT32)
    assert ctx.coerce(x, FLOAT32) is coerce.return_value
    coerce.assert_called_once_with(x, FLOAT32, program.dialect)


def test_an_error_is_located_by_the_source(program):
    ctx = context(program)
    assert str(ctx.error("wrong", NODE)) == "wrong"
    ctx.source.error.assert_called_once_with("wrong", NODE)
