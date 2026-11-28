"""Translation of the kernels for a dialect, compiled once (unit: collaborators mocked)."""

from unittest import mock

import pytest

from unigpu.backends import translation as module
from unigpu.backends.translation import BuiltProgram, CachedTranslation, KernelTranslation
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.interface import TranslatedProgram, Translator
from unigpu.core.cache import CompilationCache
from unigpu.core.driver import KernelSpec

from ..mocks import function_of, mock_of, patched

ARGS = ["array", 8]
TYPES = ("float32[:]", "int64")


@pytest.fixture
def kernel():
    spec = mock_of(KernelSpec, py_func=lambda a, n: None)
    spec.argument_types.return_value = TYPES
    return spec


@pytest.fixture
def dialect():
    return mock_of(Dialect, default_float="float64")


@pytest.fixture
def program():
    return mock_of(TranslatedProgram, source="__kernel void k() {}")


@pytest.fixture
def translate(program):
    function = function_of(Translator)
    function.return_value = program
    return function


@pytest.fixture
def cache():
    cache = mock_of(CompilationCache)
    cache.get_or_compile.side_effect = lambda owner, key, compile_: compile_()
    return cache


@pytest.fixture
def translation(dialect, translate, cache):
    return CachedTranslation(dialect, translate, cache)


def test_it_is_a_kernel_translation():
    assert issubclass(CachedTranslation, KernelTranslation)


def test_the_types_of_the_arguments_use_the_default_float_of_the_dialect(translation, kernel):
    translation.source(kernel, ARGS)
    kernel.argument_types.assert_called_once_with(ARGS, "float64")


def test_the_source_is_translated_for_the_dialect_without_cache(
        translation, kernel, dialect, translate, cache):
    assert translation.source(kernel, ARGS) == "__kernel void k() {}"
    translate.assert_called_once_with(kernel.py_func, TYPES, dialect)
    cache.get_or_compile.assert_not_called()


def test_a_program_is_translated_and_built_in_the_cache(
        translation, kernel, dialect, translate, cache, program):
    build = mock.Mock(return_value="handle")
    assert translation.compiled(kernel, ARGS, build) == BuiltProgram(program, "handle")
    cache.get_or_compile.assert_called_once_with(kernel, TYPES, mock.ANY)
    translate.assert_called_once_with(kernel.py_func, TYPES, dialect)
    build.assert_called_once_with(program)


def test_a_cached_program_is_neither_translated_nor_built_again(
        translation, kernel, translate, cache):
    cache.get_or_compile.side_effect = None
    cache.get_or_compile.return_value = "cached"
    build = mock.Mock()
    assert translation.compiled(kernel, ARGS, build) == "cached"
    translate.assert_not_called()
    build.assert_not_called()


def test_the_translated_backends_cache_their_translations(monkeypatch, dialect):
    translation = patched(monkeypatch, module, "CachedTranslation")
    cache = patched(monkeypatch, module, "WeakCompilationCache")
    assert module.translation_in(dialect) is translation.return_value
    translation.assert_called_once_with(dialect, module.translate, cache.return_value)
