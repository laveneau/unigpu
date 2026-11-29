"""ProgramBuilder alone (unit: collaborators, unique names, requests, programs, values, types
and C names mocked)."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from unigpu.compiler import program as module
from unigpu.compiler.context import FunctionRole
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.function import FunctionSpec, FunctionTranslations
from unigpu.compiler.interface import KernelInterface, TranslatedProgram
from unigpu.compiler.intrinsics import IntrinsicRegistry
from unigpu.compiler.program import Program, ProgramBuilder, RecursiveCallError
from unigpu.compiler.translated import TranslatedFunction
from unigpu.compiler.naming import UniqueNames
from unigpu.compiler.types import MemorySpace
from unigpu.compiler.values import CExpression, PointerArray

from ..mocks import function_of, mock_of, patched
from .value_doubles import BY_NAME, FLOAT32, INT32, built, expression, patched_types


def unique_names():
    """Mock of the unique names: ``base``, then ``base_2``, ``base_3``..."""
    taken = {}

    def unique(base):
        taken[base] = taken.get(base, 0) + 1
        return base if taken[base] == 1 else f"{base}_{taken[base]}"

    names = mock_of(UniqueNames)
    names.unique.side_effect = unique
    return names


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The names, the requests, the programs, the values, the types and the C names are
    mocks."""
    built(monkeypatch, module, CExpression, PointerArray)
    types = patched_types(monkeypatch, module)
    types.scalar_from_dtype.side_effect = lambda dtype: BY_NAME[dtype.name]
    types.storage_type.side_effect = lambda ty: ty
    patched(monkeypatch, module, "NameCounter", side_effect=unique_names)
    patched(monkeypatch, module, "c_identifier", side_effect=lambda name: name)
    patched(monkeypatch, module, "FunctionRequest", side_effect=lambda *fields: mock_of(
        FunctionSpec, py_func=fields[0], param_types=fields[1], role=fields[2], cname=fields[3]))
    patched(monkeypatch, module, "ProgramSource", side_effect=lambda *fields: mock_of(
        TranslatedProgram, source=fields[0], kernel_name=fields[1], slots=fields[2],
        argtypes=fields[3], build_options=fields[4]))


def fields(spec):
    return spec.py_func, spec.param_types, spec.role, spec.cname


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


def translated(code="kernel a_function() {}", uses_warps=False, **names):
    """Translated function whose code is ``code``."""
    names = {"helpers": [], "callees": [], **names}
    function = mock_of(TranslatedFunction, uses_warps=uses_warps, **names)
    function.render.return_value = code
    return function


@pytest.fixture
def dialect():
    dialect = mock_of(Dialect, warps=mock_of(WarpSyntax))
    dialect.warps.build_options.return_value = ("-warps",)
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
    program = builder.translate_kernel(a_function, [INT32])
    (program_built, spec), _ = translations.call_args
    assert program_built is builder
    assert fields(spec) == (a_function, (INT32,), FunctionRole.KERNEL, "a_function")
    assert program.source == "// header\nkernel a_function() {}\n"
    assert (program.kernel_name, program.argtypes) == ("a_function", (INT32,))


def test_the_kernel_follows_the_interface_that_the_dialect_lays_out(builder, dialect,
                                                                    translations):
    program = builder.translate_kernel(a_function, [INT32])
    kernel, interface = translations.return_value.translate.return_value, \
        dialect.kernel_interface.return_value
    dialect.kernel_interface.assert_called_once_with(kernel.kernel_parameters.return_value)
    kernel.render.assert_called_once_with(dialect, interface)
    assert program.slots == ("slot",)


def test_a_device_function_is_translated_once_per_combination_of_types(builder,
                                                                         translations):
    function = SimpleNamespace(py_func=a_function)
    first = builder.specialize(function, [expression("x", INT32)])
    assert builder.specialize(function, [expression("y", INT32)]) is first
    builder.specialize(function, [expression("z", FLOAT32)])
    specs = [call.args[1] for call in translations.call_args_list]
    assert [fields(s) for s in specs] == [
        (a_function, (INT32,), FunctionRole.DEVICE, "a_function"),
        (a_function, (FLOAT32,), FunctionRole.DEVICE, "a_function_2")]


def test_a_function_that_calls_itself_while_translated_is_refused(builder, translations):
    function = SimpleNamespace(py_func=a_function)
    translations.return_value.translate.side_effect = lambda: builder.specialize(
        function, [expression("n", INT32)])
    with pytest.raises(RecursiveCallError, match="a_function"):
        builder.specialize(function, [expression("n", INT32)])


def test_the_helpers_used_are_emitted_once_before_the_functions(builder, translations):
    builder.add_helper("_ug_min", "int _ug_min();")
    builder.add_helper("_ug_min", "ignored")
    builder.add_helper("_ug_unused", "int _ug_unused();")
    translations.return_value.translate.return_value = translated(helpers=["_ug_min"])
    source = builder.translate_kernel(a_function, [INT32]).source
    assert source == "// header\nint _ug_min();\n\nkernel a_function() {}\n"


def test_the_constant_arrays_used_are_declared_once(builder, translations):
    values = np.array([1, 2], np.int32)
    array = builder.constant_array(values, "c")
    assert builder.constant_array(values, "c") is array
    builder.constant_array(np.zeros(3, np.int32), None)
    assert array.ptr == "_ug_const_c" and array.aty.space is MemorySpace.CONSTANT
    assert (array.aty.dtype, array.aty.ndim) == (INT32, 1)
    assert array.shape == (expression("2", INT32, const=2),)
    translations.return_value.translate.return_value = translated("out[0] = _ug_const_c[0];")
    source = builder.translate_kernel(a_function, [INT32]).source
    assert "constant int _ug_const_c[] = {1, 2};" in source and "_ug_const[" not in source


def test_the_header_enables_the_types_that_the_program_uses(builder, dialect, translations):
    translations.return_value.translate.return_value = translated("double x;")
    builder.translate_kernel(a_function, [INT32])
    dialect.header.assert_called_once_with(frozenset({"float64"}))


@pytest.mark.parametrize("uses_warps, features, options", [
    (True, {"warps"}, ("-warps",)), (False, set(), ())])
def test_only_a_kernel_that_uses_warps_asks_for_them(builder, dialect, translations,
                                                     uses_warps, features, options):
    translations.return_value.translate.return_value = translated(uses_warps=uses_warps)
    program = builder.translate_kernel(a_function, [INT32])
    dialect.header.assert_called_once_with(frozenset(features))
    assert program.build_options == options


def test_the_called_functions_come_before_their_callers_once_each(builder, dialect,
                                                                   translations):
    leaf = translated("int leaf() {}")
    middle = translated("int middle() {}", callees=[leaf])
    kernel = translated("kernel k() {}", callees=[middle, leaf])
    translations.return_value.translate.return_value = kernel
    source = builder.translate_kernel(a_function, [INT32]).source
    assert source == "// header\nint leaf() {}\n\nint middle() {}\n\nkernel k() {}\n"
    leaf.render.assert_called_once_with(dialect)
