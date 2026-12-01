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
        """Translate a kernel without compiling it.

        :param kernel: kernel to translate.
        :param args: arguments that decide the types.
        :return: source of the program.
        """

    @abstractmethod
    def compiled(self, kernel: KernelSpec, args: Sequence[Any], build: Build) -> CompiledProgram:
        """Translate and compile a kernel on first use.

        :param kernel: kernel of the launch.
        :param args: arguments that decide the types.
        :param build: compilation by the driver.
        :return: the same program at each call with these types.
        """


class CachedTranslation(KernelTranslation):
    """Translation in a dialect; each program is compiled once per kernel and argument types.

    :param dialect: language of the programs.
    :param translate: the translator (:func:`unigpu.compiler.translate`).
    :param cache: remembers the compiled programs.
    """

    def __init__(self, dialect: Dialect, translate: Translator, cache: CompilationCache):
        """Keep the collaborators; nothing is translated yet."""
        self._dialect = dialect
        self._translate = translate
        self._cache = cache

    def source(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        """Translate the kernel at each call: only the compiled programs are remembered."""
        return self._program(kernel, self._types(kernel, args)).source

    def compiled(self, kernel: KernelSpec, args: Sequence[Any], build: Build) -> CompiledProgram:
        """Use the types of the arguments as the key of the cache."""
        argtypes = self._types(kernel, args)

        def compile_() -> CompiledProgram:
            """Translate, then compile, when the program is not in the cache.

            :return: the compiled program.
            """
            program = self._program(kernel, argtypes)
            return BuiltProgram(program, build(program))

        return self._cache.get_or_compile(kernel, argtypes, compile_)

    def _types(self, kernel: KernelSpec, args: Sequence[Any]) -> Tuple[Any, ...]:
        """Find the types of the arguments of a kernel, with the floats of the dialect.

        :param kernel: kernel of the launch.
        :param args: arguments of the launch.
        :return: one type per argument.
        """
        return kernel.argument_types(args, self._dialect.default_float)

    def _program(self, kernel: KernelSpec, argtypes: Tuple[Any, ...]) -> TranslatedProgram:
        """Translate a kernel for given types.

        :param kernel: kernel to translate.
        :param argtypes: one type per argument.
        :return: the translated program.
        """
        return self._translate(kernel.py_func, argtypes, self._dialect)


def translation_in(dialect: Dialect) -> KernelTranslation:
    """Assemble the translation of a translated backend (part of the composition roots,
    :meth:`Device.create_driver`).

    :param dialect: language of the programs.
    :return: the translation, with its own cache.
    """
    return CachedTranslation(dialect, translate, WeakCompilationCache())
