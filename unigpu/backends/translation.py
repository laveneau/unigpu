"""Translation of the kernels for a dialect, compiled once per kernel and types.

:class:`KernelTranslation` is what a translated driver needs: the source of a
kernel (``inspect``) and its compiled program (``launch``). The driver gives
the compilation (``build``), which depends on its backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Tuple

from ..compiler import translate
from ..compiler.dialects.base import Dialect
from ..compiler.interface import TranslatedProgram, Translator
from ..core.cache import CompilationCache, WeakCompilationCache
from ..core.driver import KernelSpec

#: Compilation of a translated program by a driver (its handle).
Build = Callable[[TranslatedProgram], Any]


class CompiledProgram(ABC):
    """Program translated and compiled by the driver (``handle`` depends on the backend)."""

    program: TranslatedProgram
    handle: Any


@dataclass(frozen=True)
class BuiltProgram(CompiledProgram):
    """Program with the handle that its driver built."""

    program: TranslatedProgram
    handle: Any


class KernelTranslation(ABC):
    """Programs of the kernels, for the arguments of a launch."""

    @abstractmethod
    def source(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Source of ``kernel`` for ``args``."""

    @abstractmethod
    def compiled(self, kernel: KernelSpec, args: Sequence[Any], build: Build) -> CompiledProgram:
        """Program of ``kernel`` for ``args``, compiled with ``build`` on first use."""


class CachedTranslation(KernelTranslation):
    """Translation in a dialect; each program is compiled once per kernel and
    argument types.

    :param translate: the translator (:func:`unigpu.compiler.translate`).
    :param cache: remembers the compiled programs.
    """

    def __init__(self, dialect: Dialect, translate: Translator, cache: CompilationCache):
        self._dialect = dialect
        self._translate = translate
        self._cache = cache

    def source(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        return self._program(kernel, self._types(kernel, args)).source

    def compiled(self, kernel: KernelSpec, args: Sequence[Any], build: Build) -> CompiledProgram:
        argtypes = self._types(kernel, args)

        def compile_() -> CompiledProgram:
            program = self._program(kernel, argtypes)
            return BuiltProgram(program, build(program))

        return self._cache.get_or_compile(kernel, argtypes, compile_)

    def _types(self, kernel: KernelSpec, args: Sequence[Any]) -> Tuple[Any, ...]:
        return kernel.argument_types(args, self._dialect.default_float)

    def _program(self, kernel: KernelSpec, argtypes: Tuple[Any, ...]) -> TranslatedProgram:
        return self._translate(kernel.py_func, argtypes, self._dialect)


def translation_in(dialect: Dialect) -> KernelTranslation:
    """Translation of the translated backends in ``dialect`` (part of their
    composition roots, :meth:`Device.create_driver`)."""
    return CachedTranslation(dialect, translate, WeakCompilationCache())
