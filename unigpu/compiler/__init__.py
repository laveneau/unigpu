"""Translator of a subset of Python to OpenCL C and Metal.

Organization (one responsibility per module):

=================  =============================================================
``source``         reading the source code and locating errors
``types``          type system and promotion rules
``typeof``         types of a launch's arguments
``values``         values handled (expressions, arrays, tuples, objects)
``scope``          symbol table (typed variables, named arrays)
``context``        services shared while translating a function
``operators``      Python operators with their exact semantics
``expressions``    translation of expressions
``statements``     translation of statements
``intrinsics``     GPU primitives, math, built-in functions (extensible registry)
``translators``    interfaces of the translators of a pass
``passes``         assembly of the translators of a pass
``function``       inference passes of a function (fixed point)
``program``        assembly of the complete program
``dialects``       syntax specific to OpenCL C and to Metal
``interface``      description of the kernel's parameters for the drivers (ABI)
``signatures``     numba-style type signatures
=================  =============================================================
"""

from typing import Any, Callable, Sequence

from .dialects import DIALECTS, Dialect, MetalDialect, OpenCLDialect
from .interface import ParamSlot, SlotKind, TranslatedProgram
from .intrinsics import default_registry
from .function import FunctionTranslatorFactory
from .passes import translators_of
from .program import ProgramBuilder
from .signatures import Signature, SignatureError, parse_signature, parse_signatures
from .typeof import typeof


def translate(py_func: Callable[..., Any], argtypes: Sequence[Any],
              dialect: Dialect) -> TranslatedProgram:
    """Translate a kernel for given argument types.

    :param py_func: Python function of the kernel.
    :param argtypes: argument types (:class:`~unigpu.compiler.types.ScalarType` or
    :class:`~unigpu.compiler.types.ArrayType`).
    :param dialect: target language (:class:`OpenCLDialect`, :class:`MetalDialect`).
    :return: complete program, with the device functions that the kernel calls.
    :raises TranslationError: if the kernel leaves the supported subset.
    """
    builder = ProgramBuilder(dialect, default_registry(), FunctionTranslatorFactory(translators_of))
    return builder.translate_kernel(py_func, argtypes)


__all__ = ["DIALECTS", "Dialect", "MetalDialect", "OpenCLDialect", "ParamSlot",
           "ProgramBuilder", "Signature", "SignatureError", "SlotKind", "TranslatedProgram",
           "parse_signature", "parse_signatures", "translate", "typeof"]
