"""Contract of the contexts of a function: what the translators may expect of the context of
every function they translate (Liskov substitution), checked on the kernel and on the device
functions. The source, the scope and the program are mocked."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import DeviceFunctionContext, FunctionContext, KernelContext
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics.registry import IntrinsicRegistry
from unigpu.compiler.program import Program
from unigpu.compiler.scope import Scope
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.values import Expr
from unigpu.errors import TranslationError

from unit.mocks import mock_of, realizes

NODE = ast.Name("s")


class ContextContract:
    """What every context guarantees; a realization says whether it is a kernel's."""

    realization: type
    is_kernel: bool

    def context(self):
        source = mock_of(FunctionSource, param_names=("a", "n"))
        source.error.side_effect = lambda message, node=None: TranslationError(message)
        program = mock_of(Program, dialect=mock_of(Dialect, default_float=T.FLOAT32),
                          registry=mock_of(IntrinsicRegistry))
        ctx = self.realization(source, mock_of(Scope), program)
        ctx.start_pass()
        return ctx

    def test_it_is_the_context_of_a_function(self):
        assert realizes(self.realization, FunctionContext)
        assert self.context().is_kernel is self.is_kernel

    def test_it_gives_the_dialect_and_the_primitives_of_the_program(self):
        ctx = self.context()
        assert ctx.dialect is ctx.program.dialect and ctx.registry is ctx.program.registry
        assert ctx.default_float is T.FLOAT32

    def test_the_features_of_the_kernel_are_refused_out_of_the_kernel(self):
        ctx = self.context()
        if self.is_kernel:
            ctx.require_kernel("cuda.shared.array", NODE)
        else:
            with pytest.raises(TranslationError, match=r"cuda\.shared\.array"):
                ctx.require_kernel("cuda.shared.array", NODE)

    def test_its_errors_are_located_by_the_source(self):
        ctx = self.context()
        error = ctx.error("bad", NODE)
        assert isinstance(error, TranslationError)
        ctx.source.error.assert_called_once_with("bad", NODE)

    def test_the_parameters_are_defined_and_the_variables_once_assigned(self):
        ctx = self.context()
        ctx.check_defined("a", NODE)
        with pytest.raises(TranslationError, match="before being defined"):
            ctx.check_defined("s", NODE)
        ctx.scope.type_of.return_value = T.INT64
        assert ctx.assign("s", T.INT32, False) is T.INT64
        ctx.check_defined("s", NODE)

    @pytest.mark.parametrize("changed", [True, False])
    def test_a_type_that_changes_asks_for_one_more_pass(self, changed):
        ctx = self.context()
        ctx.scope.assign.return_value = changed
        ctx.assign("s", T.INT32, False)
        assert ctx.state.changed is changed
        ctx.start_pass()
        assert not ctx.state.changed

    def test_the_return_type_is_the_first_returned(self):
        ctx = self.context()
        assert ctx.merge_return(mock_of(Expr, ty=T.INT32, weak=False)) is T.INT32
        assert ctx.return_type is T.INT32 and ctx.state.changed

    def test_the_temporaries_of_a_pass_are_unique(self):
        ctx = self.context()
        names = [ctx.temporary(), ctx.temporary(), ctx.temporary("_ug_stop")]
        assert len(set(names)) == 3

    def test_a_helper_is_added_to_the_program_and_named(self):
        ctx = self.context()
        assert ctx.require_helper("helper", "code") == "helper"
        ctx.require_helper("helper", "code")
        assert ctx.state.helpers == ["helper"]
        ctx.program.add_helper.assert_called_with("helper", "code")

    def test_the_declarations_are_kept_in_order(self):
        ctx = self.context()
        ctx.declare("int x;")
        ctx.declare("int y;")
        assert ctx.state.declarations == ["int x;", "int y;"]


class TestKernelContext(ContextContract):
    realization = KernelContext
    is_kernel = True


class TestDeviceFunctionContext(ContextContract):
    realization = DeviceFunctionContext
    is_kernel = False
