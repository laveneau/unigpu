"""ProgramBuilder alone (unit: collaborators mocked)."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionRole
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.function import FunctionRequest, FunctionTranslations
from unigpu.compiler.interface import KernelInterface
from unigpu.compiler.intrinsics import IntrinsicRegistry
from unigpu.compiler.program import Program, ProgramBuilder, RecursiveCallError
from unigpu.compiler.translated import TranslatedFunction
from unigpu.compiler.values import CExpression

from ..mocks import function_of, mock_of


def test_the_builder_realizes_the_services_of_the_program():
    assert issubclass(ProgramBuilder, Program)
    assert Program.__abstractmethods__ == {"add_helper", "constant_array", "specialize"}


def test_the_functions_reach_the_dialect_and_the_primitives_through_the_program(dialect,
                                                                               translations):
    registry = mock_of(IntrinsicRegistry)
    builder = ProgramBuilder(dialect, registry, translations)
    assert builder.dialect is dialect and builder.registry is registry


def test_a_specialization_is_asked_for_a_function_and_its_arguments_only():
    """The caller locates the errors: the program knows neither its nodes nor its context."""
    assert list(inspect.signature(Program.specialize).parameters) == ["self", "function",
                                                                       "arguments"]


def a_function(a, n):
    pass


def translated(code="kernel a_function() {}", helpers=(), callees=()):
    """Translated function whose code is ``code``."""
    function = mock_of(TranslatedFunction, helpers=list(helpers), callees=list(callees))
    function.render.return_value = code
    return function


@pytest.fixture
def dialect():
    dialect = mock_of(Dialect)
    dialect.kernel_interface.return_value = mock_of(KernelInterface, slots=("slot",))
    dialect.ctype.return_value = "int"
    dialect.header.return_value = "// header"
    dialect.literal.side_effect = lambda value, ty: str(value)
    dialect.constant_declaration.side_effect = lambda ctype, name, values: (
        f"constant {ctype} {name}[] = {{{', '.join(values)}}};")
    return dialect


@pytest.fixture
def translations():
    """Translation of each function: by default, a kernel without body."""
    translations = function_of(FunctionTranslations)
    translations.return_value.translate.return_value = translated()
    return translations


@pytest.fixture
def builder(dialect, translations):
    return ProgramBuilder(dialect, mock_of(IntrinsicRegistry), translations)


def test_a_kernel_is_translated_then_assembled_after_the_header(builder, dialect,
                                                                 translations):
    program = builder.translate_kernel(a_function, [T.INT32])
    translations.assert_called_once_with(
        builder, FunctionRequest(a_function, (T.INT32,), FunctionRole.KERNEL, "a_function"))
    assert program.source == "// header\nkernel a_function() {}\n"
    assert (program.kernel_name, program.argtypes) == ("a_function", (T.INT32,))


def test_the_kernel_follows_the_interface_that_the_dialect_lays_out(builder, dialect,
                                                                    translations):
    program = builder.translate_kernel(a_function, [T.INT32])
    kernel, interface = translations.return_value.translate.return_value, \
        dialect.kernel_interface.return_value
    dialect.kernel_interface.assert_called_once_with(kernel.kernel_parameters.return_value)
    kernel.render.assert_called_once_with(dialect, interface)
    assert program.slots == ("slot",)


def test_a_device_function_is_translated_once_per_combination_of_types(builder,
                                                                         translations):
    function = SimpleNamespace(py_func=a_function)
    first = builder.specialize(function, [CExpression("x", T.INT32)])
    assert builder.specialize(function, [CExpression("y", T.INT32)]) is first
    builder.specialize(function, [CExpression("z", T.FLOAT32)])
    specs = [call.args[1] for call in translations.call_args_list]
    assert [(s.param_types, s.role, s.cname) for s in specs] == [
        ((T.INT32,), FunctionRole.DEVICE, "a_function"),
        ((T.FLOAT32,), FunctionRole.DEVICE, "a_function_2")]


def test_a_function_that_calls_itself_while_translated_is_refused(builder, translations):
    function = SimpleNamespace(py_func=a_function)
    translations.return_value.translate.side_effect = lambda: builder.specialize(
        function, [CExpression("n", T.INT32)])
    with pytest.raises(RecursiveCallError, match="a_function"):
        builder.specialize(function, [CExpression("n", T.INT32)])


def test_the_helpers_used_are_emitted_once_before_the_functions(builder, translations):
    builder.add_helper("_ug_min", "int _ug_min();")
    builder.add_helper("_ug_min", "ignored")
    builder.add_helper("_ug_unused", "int _ug_unused();")
    translations.return_value.translate.return_value = translated(helpers=["_ug_min"])
    source = builder.translate_kernel(a_function, [T.INT32]).source
    assert source == "// header\nint _ug_min();\n\nkernel a_function() {}\n"


def test_the_constant_arrays_used_are_declared_once(builder, translations):
    values = np.array([1, 2], np.int32)
    array = builder.constant_array(values, "c")
    assert builder.constant_array(values, "c") is array
    builder.constant_array(np.zeros(3, np.int32), None)
    assert array.ptr == "_ug_const_c" and array.aty.space is T.MemorySpace.CONSTANT
    assert [e.const for e in array.shape] == [2]
    translations.return_value.translate.return_value = translated("out[0] = _ug_const_c[0];")
    source = builder.translate_kernel(a_function, [T.INT32]).source
    assert "constant int _ug_const_c[] = {1, 2};" in source and "_ug_const[" not in source


def test_the_header_enables_the_types_that_the_program_uses(builder, dialect, translations):
    translations.return_value.translate.return_value = translated("double x;")
    builder.translate_kernel(a_function, [T.INT32])
    dialect.header.assert_called_once_with(frozenset({"float64"}))


def test_the_called_functions_come_before_their_callers_once_each(builder, dialect,
                                                                   translations):
    leaf = translated("int leaf() {}")
    middle = translated("int middle() {}", callees=[leaf])
    kernel = translated("kernel k() {}", callees=[middle, leaf])
    translations.return_value.translate.return_value = kernel
    source = builder.translate_kernel(a_function, [T.INT32]).source
    assert source == "// header\nint leaf() {}\n\nint middle() {}\n\nkernel k() {}\n"
    leaf.render.assert_called_once_with(dialect)
