"""The entry point of the translator, its composition root (unit: the builder of the
program, the registry of the primitives and the factory of the translators are mocked)."""

from unigpu import compiler
from unigpu.compiler.dialects.base import Dialect

from ..mocks import mock_of, patched


def kernel(a):
    a[0] = 1


def test_a_kernel_is_translated_by_a_program_of_the_primitives(monkeypatch):
    builder = patched(monkeypatch, compiler, "ProgramBuilder")
    registry = patched(monkeypatch, compiler, "default_registry")
    factory = patched(monkeypatch, compiler, "FunctionTranslatorFactory")
    dialect = mock_of(Dialect)
    assert compiler.translate(kernel, ["types"], dialect) is \
        builder.return_value.translate_kernel.return_value
    factory.assert_called_once_with(compiler.translators_of)
    builder.assert_called_once_with(dialect, registry.return_value, factory.return_value)
    builder.return_value.translate_kernel.assert_called_once_with(kernel, ["types"])
