"""FunctionTranslator and its factory alone (unit: collaborators, pass states, requests,
values, types, codes and C names mocked)."""

import ast
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from unigpu.compiler import function as module
from unigpu.compiler.context import FunctionContext, FunctionRole
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.names import DYNAMIC_SHARED_BYTES
from unigpu.compiler.function import (FunctionRequest, FunctionSpec, FunctionTranslation,
                                      FunctionTranslations, FunctionTranslator,
                                      FunctionTranslatorFactory)
from unigpu.compiler.program import Program
from unigpu.compiler.scope import Scope, SymbolTable, Variable
from unigpu.compiler.source import FunctionSource, ParsedSource
from unigpu.compiler.translators import PassTranslators
from unigpu.compiler.values import CExpression, PointerArray
from unigpu.errors import TranslationError

from ..mocks import function_of, mock_of, patched, realizes
from .statement_doubles import pass_state
from .value_doubles import FLOAT32, FLOAT64, INT32, array_type, built, patched_types

ARRAY = array_type(FLOAT32, 2)
BODY = [ast.Pass()]


def a_function(a, n):
    pass


def spec(*param_types, role=FunctionRole.DEVICE):
    return mock_of(FunctionSpec, py_func=a_function, param_types=tuple(param_types), role=role,
                   cname="a_function_2")


def context(param_names=("a", "n"), assigned=(), supports_float64=True, passes=1):
    """Context of a function whose types change during the first ``passes - 1`` passes."""
    source = mock_of(FunctionSource, name="a_function", param_names=param_names,
                     assigned_names=frozenset(assigned), body=BODY, tree=ast.Module())
    source.error.side_effect = lambda message, node=None: TranslationError(message)
    ctx = mock_of(FunctionContext, source=source, scope=mock_of(Scope), return_type=INT32,
                  dialect=mock_of(Dialect, name="Metal", supports_float64=supports_float64),
                  state=pass_state())
    ctx.error.side_effect = source.error.side_effect
    ctx.scope.local_variables.return_value = [("s", mock_of(Variable, ty=FLOAT32))]
    states = [pass_state(changed=True) for _ in range(passes - 1)] + [pass_state()]
    ctx.start_pass.side_effect = lambda: setattr(ctx, "state", states.pop(0))
    return ctx


@pytest.fixture
def translators():
    return function_of(PassTranslators)


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The values, the types, the C names and the codes of the functions are mocks."""
    patched_types(monkeypatch, module)
    patched(monkeypatch, module, "c_identifier", side_effect=lambda name: f"{name}_")
    patched(monkeypatch, module, "shape_name", side_effect=lambda cname, d: f"{cname}__shape{d}")
    codes = {role: create_autospec(cls) for role, cls in FunctionTranslator.CODES.items()}
    monkeypatch.setattr(FunctionTranslator, "CODES", codes)
    expression, array = built(monkeypatch, module, CExpression, PointerArray)
    return SimpleNamespace(codes=codes, expression=expression, array=array)


def test_the_translator_and_its_factory_realize_their_interfaces():
    assert issubclass(FunctionTranslator, FunctionTranslation)
    assert issubclass(FunctionTranslatorFactory, FunctionTranslations)
    assert realizes(FunctionRequest, FunctionSpec)


def test_the_body_is_translated_once_per_pass_until_the_types_are_fixed(translators):
    ctx = context(passes=3)
    FunctionTranslator(spec(ARRAY, INT32), ctx, translators).translate()
    assert translators.call_count == ctx.start_pass.call_count == 3
    translators.assert_called_with(ctx)
    translators.return_value.body.assert_called_with(BODY)


def test_an_inference_that_does_not_converge_is_an_error(translators):
    ctx = context(passes=module.MAX_PASSES + 1)
    with pytest.raises(TranslationError, match="type inference does not converge"):
        FunctionTranslator(spec(ARRAY, INT32), ctx, translators).translate()
    assert ctx.start_pass.call_count == module.MAX_PASSES
    ctx.error.assert_called_once_with("type inference does not converge", ctx.source.tree)


@pytest.mark.parametrize("role", list(FunctionRole))
def test_the_code_of_the_last_pass_is_that_of_the_role(collaborators, translators, role):
    ctx = context()
    translated = FunctionTranslator(spec(ARRAY, INT32, role=role), ctx, translators).translate()
    code = collaborators.codes[role]
    assert translated is code.return_value
    state = ctx.state
    code.assert_called_once_with(
        cname="a_function_2", param_names=("a", "n"), param_types=(ARRAY, INT32),
        return_type=INT32, body=state.writer.lines, declarations=[], local_variables=[
            ("s", FLOAT32)], helpers=[], callees=[], uses_dynamic_shared=False,
        uses_sync_counter=False, uses_warps=False)


def test_the_parameters_are_declared_in_the_scope_of_the_function(collaborators, translators):
    ctx = context()
    FunctionTranslator(spec(ARRAY, INT32), ctx, translators).translate()
    collaborators.array.assert_called_once()
    cname, aty, extents = collaborators.array.call_args.args
    assert (cname, aty) == ("a_", ARRAY) and [e.code for e in extents] == \
        ["a___shape0", "a___shape1"]
    assert all(e.ty is INT32 for e in extents)
    (name, array), _ = ctx.scope.declare_array_parameter.call_args
    assert name == "a" and array.ptr == "a_"
    ctx.scope.declare_scalar_parameter.assert_called_once_with("n", INT32)
    assert ctx.invariant_names == {DYNAMIC_SHARED_BYTES, "a___shape0", "a___shape1", "n_"}


def test_a_reassigned_parameter_is_not_invariant(translators):
    ctx = context(assigned=("n",))
    FunctionTranslator(spec(ARRAY, INT32), ctx, translators).translate()
    assert "n_" not in ctx.invariant_names


def test_the_number_of_arguments_must_be_that_of_the_parameters(translators):
    with pytest.raises(TranslationError, match=r"a_function\(\) expects 2 argument\(s\), 1"):
        FunctionTranslator(spec(INT32), context(), translators).translate()
    translators.assert_not_called()


@pytest.mark.parametrize("param_type", [array_type(FLOAT64, 1), FLOAT64])
def test_float64_is_refused_where_the_dialect_does_not_support_it(translators, param_type):
    ctx = context(supports_float64=False)
    with pytest.raises(TranslationError, match="argument 'a' is float64, which the Metal"):
        FunctionTranslator(spec(param_type, INT32), ctx, translators).translate()


def test_float64_is_accepted_where_the_dialect_supports_it(translators):
    FunctionTranslator(spec(FLOAT64, INT32), context(), translators).translate()


@pytest.fixture
def constructors(monkeypatch):
    """The classes that the factory instantiates, replaced by mocks."""
    mocks = {}
    for cls in (ParsedSource, SymbolTable, FunctionTranslator):
        mocks[cls.__name__] = create_autospec(cls)
        monkeypatch.setattr(module, cls.__name__, mocks[cls.__name__])
    for role, cls in FunctionTranslatorFactory.CONTEXTS.items():
        mocks[cls.__name__] = create_autospec(cls)
        monkeypatch.setitem(FunctionTranslatorFactory.CONTEXTS, role, mocks[cls.__name__])
    return SimpleNamespace(**mocks)


@pytest.mark.parametrize("role, context_class", [(FunctionRole.KERNEL, "KernelContext"),
                                                 (FunctionRole.DEVICE, "DeviceFunctionContext")])
def test_the_factory_gives_each_function_its_source_scope_and_context(constructors, translators,
                                                                       role, context_class):
    program = mock_of(Program, dialect=mock_of(Dialect, default_float=FLOAT32))
    wanted = spec(INT32, INT32, role=role)
    translation = FunctionTranslatorFactory(translators)(program, wanted)
    constructors.ParsedSource.assert_called_once_with(a_function)
    constructors.SymbolTable.assert_called_once_with(FLOAT32)
    context_of = getattr(constructors, context_class)
    context_of.assert_called_once_with(constructors.ParsedSource.return_value,
                                       constructors.SymbolTable.return_value, program)
    constructors.FunctionTranslator.assert_called_once_with(
        wanted, context_of.return_value, translators)
    assert translation is constructors.FunctionTranslator.return_value
