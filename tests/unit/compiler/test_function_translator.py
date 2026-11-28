"""FunctionTranslator and its factory alone (unit: collaborators mocked)."""

import ast
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from unigpu.compiler import function as module
from unigpu.compiler import types as T
from unigpu.compiler.context import FunctionContext, FunctionRole, InferencePass
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.names import DYNAMIC_SHARED_BYTES
from unigpu.compiler.function import (FunctionRequest, FunctionTranslation, FunctionTranslations,
                                      FunctionTranslator, FunctionTranslatorFactory)
from unigpu.compiler.program import Program
from unigpu.compiler.scope import Scope, SymbolTable
from unigpu.compiler.source import FunctionSource, ParsedSource
from unigpu.compiler.translated import DeviceFunctionCode
from unigpu.compiler.translators import PassTranslators
from unigpu.compiler.values import ArrayValue
from unigpu.errors import TranslationError

from ..mocks import function_of, mock_of

ARRAY = T.ContiguousArrayType(T.FLOAT32, 2, T.MemorySpace.GLOBAL)
BODY = [ast.Pass()]


def a_function(a, n):
    pass


def spec(*param_types, role=FunctionRole.DEVICE):
    return FunctionRequest(a_function, tuple(param_types), role, "a_function_2")


def context(param_names=("a", "n"), assigned=(), supports_float64=True, passes=1):
    """Context of a function whose types change during the first ``passes - 1`` passes."""
    source = mock_of(FunctionSource, name="a_function", param_names=param_names,
                     assigned_names=frozenset(assigned), body=BODY, tree=ast.Module())
    source.error.side_effect = lambda message, node=None: TranslationError(message)
    ctx = mock_of(FunctionContext, source=source, scope=mock_of(Scope), return_type=T.INT32,
                  dialect=mock_of(Dialect, name="Metal", supports_float64=supports_float64),
                  state=InferencePass())
    ctx.error.side_effect = source.error.side_effect
    states = [InferencePass(changed=True) for _ in range(passes - 1)] + [InferencePass()]
    ctx.start_pass.side_effect = lambda: setattr(ctx, "state", states.pop(0))
    return ctx


@pytest.fixture
def translators():
    return function_of(PassTranslators)


def test_the_translator_and_its_factory_realize_their_interfaces():
    assert issubclass(FunctionTranslator, FunctionTranslation)
    assert issubclass(FunctionTranslatorFactory, FunctionTranslations)


def test_the_body_is_translated_once_per_pass_until_the_types_are_fixed(translators):
    ctx = context(passes=3)
    translated = FunctionTranslator(spec(ARRAY, T.INT32), ctx, translators).translate()
    assert translators.call_count == ctx.start_pass.call_count == 3
    translators.assert_called_with(ctx)
    translators.return_value.body.assert_called_with(BODY)
    assert isinstance(translated, DeviceFunctionCode)
    assert (translated.cname, translated.return_type) == ("a_function_2", T.INT32)
    assert translated.param_names == ("a", "n") and translated.param_types == (ARRAY, T.INT32)


def test_the_parameters_are_declared_in_the_scope_of_the_function(translators):
    ctx = context()
    FunctionTranslator(spec(ARRAY, T.INT32), ctx, translators).translate()
    (name, array), _ = ctx.scope.declare_array_parameter.call_args
    assert name == "a" and isinstance(array, ArrayValue) and array.aty == ARRAY
    assert [e.code for e in array.shape] == ["a__shape0", "a__shape1"]
    ctx.scope.declare_scalar_parameter.assert_called_once_with("n", T.INT32)
    assert ctx.invariant_names == {DYNAMIC_SHARED_BYTES, "a__shape0", "a__shape1", "n"}


def test_a_reassigned_parameter_is_not_invariant(translators):
    ctx = context(assigned=("n",))
    FunctionTranslator(spec(ARRAY, T.INT32), ctx, translators).translate()
    assert "n" not in ctx.invariant_names


def test_the_number_of_arguments_must_be_that_of_the_parameters(translators):
    with pytest.raises(TranslationError, match=r"a_function\(\) expects 2 argument\(s\), 1"):
        FunctionTranslator(spec(T.INT32), context(), translators).translate()
    translators.assert_not_called()


def test_float64_is_refused_where_the_dialect_does_not_support_it(translators):
    ctx = context(supports_float64=False)
    with pytest.raises(TranslationError, match="argument 'a' is float64, which the Metal"):
        FunctionTranslator(spec(T.ContiguousArrayType(T.FLOAT64, 1), T.INT32), ctx,
                           translators).translate()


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
    program = mock_of(Program, dialect=mock_of(Dialect, default_float=T.FLOAT32))
    wanted = spec(T.INT32, T.INT32, role=role)
    translation = FunctionTranslatorFactory(translators)(program, wanted)
    constructors.ParsedSource.assert_called_once_with(a_function)
    constructors.SymbolTable.assert_called_once_with(T.FLOAT32)
    context_of = getattr(constructors, context_class)
    context_of.assert_called_once_with(constructors.ParsedSource.return_value,
                                       constructors.SymbolTable.return_value, program)
    constructors.FunctionTranslator.assert_called_once_with(
        wanted, context_of.return_value, translators)
    assert translation is constructors.FunctionTranslator.return_value
