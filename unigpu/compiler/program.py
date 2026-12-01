"""Assembly of a program: kernel, device functions, constants and helper functions."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from . import types as T
from .context import FunctionRole
from .dialects.base import Dialect
from .function import FunctionRequest, FunctionSpec, FunctionTranslations
from .interface import KernelInterface, ProgramSource, TranslatedProgram
from .intrinsics import IntrinsicRegistry
from .naming import NameCounter, c_identifier
from .translated import ParamType, TranslatedFunction
from .values import ArrayValue, CExpression, Expr, PointerArray

Argument = Union[Expr, ArrayValue]

#: Feature of the programs that use the warps.
_WARPS = frozenset({"warps"})


class RecursiveCallError(Exception):
    """A device function calls itself, directly or not: GPUs do not support it."""


class Program(ABC):
    """Services of the program being built, for the translation of its functions."""

    dialect: Dialect
    #: The primitives that the functions can call.
    registry: IntrinsicRegistry

    @abstractmethod
    def add_helper(self, name: str, code: str) -> None:
        """Register a helper function; one that is already there stays.

        :param name: C name of the function.
        :param code: its code.
        """

    @abstractmethod
    def constant_array(self, array: np.ndarray, hint: Optional[str]) -> ArrayValue:
        """Put an array in constant memory, once.

        :param array: array that gives the contents.
        :param hint: name of the array in the kernel, if it has one.
        :return: array in constant memory.
        """

    @abstractmethod
    def specialize(self, function: Any, arguments: Sequence[Argument]) -> TranslatedFunction:
        """Translate a device function for the types of its arguments, once per combination of
        types.

        :param function: the device function.
        :param arguments: arguments of a call.
        :return: the translated function.
        :raises RecursiveCallError: if it is being translated already (recursion, not supported
            on GPUs).
        """


class ProgramBuilder(Program):
    """Build the C program of a kernel.

    Shared by every function of a translation, it centralizes: the helper
    functions (emitted only once), the constant arrays, the specializations of
    device functions (one per combination of types) and the uniqueness of C
    names.

    :param dialect: language of the program.
    :param registry: the primitives that the functions can call.
    :param translations: translation of each function of the program.
    """

    def __init__(self, dialect: Dialect, registry: IntrinsicRegistry,
                 translations: FunctionTranslations):
        """Start with an empty program."""
        self.dialect = dialect
        self.registry = registry
        self.translations = translations
        self._helpers: Dict[str, str] = {}
        self._constants: Dict[int, Tuple[np.ndarray, ArrayValue, str]] = {}
        self._specializations: Dict[Tuple[Any, ...], Optional[TranslatedFunction]] = {}
        self._names = NameCounter()

    # -- services called during the translation -----------------------------------------
    def add_helper(self, name: str, code: str) -> None:
        """Keep the first code given for a name."""
        self._helpers.setdefault(name, code)

    def constant_array(self, array: np.ndarray, hint: Optional[str]) -> ArrayValue:
        """Keep the array, so that its ``id`` is never used by another one."""
        entry = self._constants.get(id(array))
        if entry is None:
            entry = self._constants[id(array)] = self._constant(array, hint)
        return entry[1]

    def _constant(self, array: np.ndarray,
                  hint: Optional[str]) -> Tuple[np.ndarray, ArrayValue, str]:
        """Prepare an array in constant memory.

        :param array: array that gives the contents.
        :param hint: name of the array in the kernel, if it has one.
        :return: ``array``, the array in constant memory that holds it, and its declaration.
        """
        dtype = T.storage_type(T.scalar_from_dtype(array.dtype))
        name = self._names.unique("_ug_const_" + c_identifier(hint) if hint else "_ug_const")
        values = [self.dialect.literal(v, dtype) for v in np.asarray(array).ravel().tolist()]
        declaration = self.dialect.constant_declaration(self.dialect.ctype(dtype), name, values)
        extents = tuple(CExpression(str(n), T.INT32, const=n) for n in array.shape)
        aty = T.ContiguousArrayType(dtype, array.ndim, T.MemorySpace.CONSTANT)
        return array, PointerArray(name, aty, extents), declaration

    def specialize(self, function: Any, arguments: Sequence[Argument]) -> TranslatedFunction:
        """Mark the function while it is being translated, to recognize a recursion."""
        param_types = tuple(a.aty if isinstance(a, ArrayValue) else a.ty for a in arguments)
        key = (id(function.py_func), param_types)
        if key not in self._specializations:
            self._specializations[key] = None  # being translated
            self._specializations[key] = self._specialized(function.py_func, param_types)
        translated = self._specializations[key]
        if translated is None:
            raise RecursiveCallError(function.py_func.__name__)
        return translated

    def _specialized(self, py_func: Callable[..., Any],
                     param_types: Tuple[ParamType, ...]) -> TranslatedFunction:
        """Translate a device function under a unique name.

        :param py_func: its Python function.
        :param param_types: type of each parameter.
        :return: the translated function.
        """
        cname = self._names.unique(c_identifier(py_func.__name__))
        return self._translate(FunctionRequest(py_func, param_types, FunctionRole.DEVICE, cname))

    # -- entry point ----------------------------------------------------------------------
    def translate_kernel(self, py_func: Callable[..., Any],
                         argtypes: Sequence[ParamType]) -> TranslatedProgram:
        """Translate a kernel and assemble the complete program.

        :param py_func: Python function of the kernel.
        :param argtypes: type of each argument.
        :return: the program, with its ABI and its compilation options.
        :raises TranslationError: if the kernel leaves the supported subset.
        """
        cname = self._names.unique(c_identifier(py_func.__name__))
        kernel = self._translate(FunctionRequest(py_func, tuple(argtypes), FunctionRole.KERNEL,
                                              cname))
        interface = self.dialect.kernel_interface(kernel.kernel_parameters())
        options = self.dialect.warps.build_options() if kernel.uses_warps else ()
        return ProgramSource(self._assemble(kernel, interface), cname, interface.slots,
                             tuple(argtypes), options)

    def _translate(self, spec: FunctionSpec) -> TranslatedFunction:
        """Translate a function of the program.

        :param spec: function to translate.
        :return: the translated function.
        """
        return self.translations(self, spec).translate()

    # -- assembly ------------------------------------------------------------------------
    def _assemble(self, kernel: TranslatedFunction, interface: KernelInterface) -> str:
        """Put the parts of the program in order: header, helper functions, constants, device
        functions, then kernel.

        :param kernel: the translated kernel.
        :param interface: its parameters as the dialect lays them out.
        :return: complete source.
        """
        functions = _callees_in_dependency_order(kernel)
        rendered = [*(f.render(self.dialect) for f in functions),
                    kernel.render(self.dialect, interface)]
        helpers = [self._helpers[name] for name in _used_helpers([*functions, kernel])]
        body = "\n\n".join(helpers + self._used_constants("\n\n".join(rendered)) + rendered)
        features = _features(body) | (_WARPS if kernel.uses_warps else frozenset())
        return self.dialect.header(features) + "\n" + body + "\n"

    def _used_constants(self, code: str) -> List[str]:
        """Find the declarations of the constant arrays that the functions use.

        :param code: code of all the functions.
        :return: the declarations as one chunk, or nothing.
        """
        constants = [declaration for _, value, declaration in self._constants.values()
                     if re.search(rf"\b{re.escape(value.ptr)}\b", code)]
        return ["\n".join(constants)] if constants else []


def _features(code: str) -> FrozenSet[str]:
    """Find the optional types (``float64``, ``float16``) that a program uses.

    :param code: code of the program, without its header.
    :return: their names.
    """
    return frozenset(name for name, ctype in (("float64", "double"), ("float16", "half"))
                     if re.search(rf"\b{ctype}\b", code))


def _callees_in_dependency_order(root: TranslatedFunction) -> List[TranslatedFunction]:
    """List the device functions called by a kernel, directly or not (postorder traversal).

    :param root: the kernel.
    :return: each function once, before its callers.
    """
    ordered: List[TranslatedFunction] = []
    _append_callees(root, ordered, set())
    return ordered


def _append_callees(function: TranslatedFunction, ordered: List[TranslatedFunction],
                    seen: Set[int]) -> None:
    """Append the functions called by another one, after their own callees.

    :param function: function that calls the others.
    :param ordered: the functions already found, completed by this function.
    :param seen: the functions already examined (by their ``id``), completed too.
    """
    for callee in function.callees:
        if id(callee) not in seen:
            seen.add(id(callee))
            _append_callees(callee, ordered, seen)
            ordered.append(callee)


def _used_helpers(functions: Sequence[TranslatedFunction]) -> List[str]:
    """List the helper functions that are used.

    :param functions: the functions of the program.
    :return: each name once, in the order of use.
    """
    names: List[str] = []
    for function in functions:
        names.extend(n for n in function.helpers if n not in names)
    return names
