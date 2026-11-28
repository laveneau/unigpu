"""The entry point of the translator, its composition root (unit: the builder of the
program is mocked)."""

from unittest import mock

from unigpu import compiler
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.function import FunctionTranslatorFactory
from unigpu.compiler.intrinsics import default_registry

from ..mocks import mock_of


def kernel(a):
    a[0] = 1


def test_a_kernel_is_translated_by_a_program_of_the_primitives(monkeypatch):
    builder = mock.Mock()
    monkeypatch.setattr(compiler, "ProgramBuilder", builder)
    dialect = mock_of(Dialect)
    assert compiler.translate(kernel, ["types"], dialect) is \
        builder.return_value.translate_kernel.return_value
    used_dialect, registry, factory = builder.call_args.args
    assert (used_dialect, registry) == (dialect, default_registry())
    assert isinstance(factory, FunctionTranslatorFactory)
    builder.return_value.translate_kernel.assert_called_once_with(kernel, ["types"])
