"""Rewriting of a unigpu kernel for numba's compiler (``unigpu`` → ``numba.cuda``)."""

from __future__ import annotations

import ast
import copy
import types
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Set

from ...compiler.source import FunctionSource, ParsedSource, SourceReader, TreeRewriter
from ...core.cache import WeakCompilationCache
from ...core.code import code_names
from ...core.driver import KernelSpec
from ...errors import UnigpuError
from .equivalents import ModuleEquivalents, NumbaEquivalents, ObjectEquivalents
from .simulator import add_missing_types, is_cuda_simulator, simulator_objects


#: Modules whose contents are replaced by ``numba.cuda`` in kernels.
_UNIGPU_MODULES = frozenset({"unigpu", "unigpu.lang", "unigpu.lang.stubs"})

#: Name, in a rewritten kernel, of the numba module (``numba.cuda`` or ``numba.hip``).
NUMBA_MODULE_NAME = "_ug_numba"


class KernelRebinder(ABC):
    """Prepare a unigpu function for numba's compiler."""

    @abstractmethod
    def kernel(self, kernel: KernelSpec) -> Any:
        """Hand a kernel to numba.

        :param kernel: kernel to prepare.
        :return: its numba dispatcher, new at each call.
        """

    @abstractmethod
    def device_function(self, function: Any) -> Any:
        """Hand a device function to numba, once per function.

        :param function: device function of unigpu.
        :return: the numba device function.
        :raises UnigpuError: if device functions call one another recursively.
        """

    @abstractmethod
    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Copy a function, and make the globals it uses point to numba.

        :param py_func: function written for unigpu, left as it is.
        :return: the copy.
        :raises UnigpuError: if it must be rewritten and its source is unavailable.
        """

    @abstractmethod
    def replacement(self, value: Any) -> Any:
        """Find what replaces an object in a kernel.

        :param value: object that the kernel refers to.
        :return: its numba equivalent, ``value`` itself if it has none.
        """


def rebinder_for(module: Any) -> KernelRebinder:
    """Assemble the rebinder to a numba module.

    :param module: ``numba.cuda``, ``numba.hip`` (which are given their missing types) or numba's
        simulator.
    :return: the rebinder.
    """
    if is_cuda_simulator(module):
        return NumbaRebinder(module, ObjectEquivalents(simulator_objects()))
    add_missing_types(module)
    return NumbaRebinder(module, ModuleEquivalents(module))


class NumbaRebinder(KernelRebinder):
    """Rebinder of the functions to the objects of one numba module.

    :param module: ``numba.cuda`` or ``numba.hip`` (or numba's simulator).
    :param equivalents: numba objects replacing those of unigpu.
    :param sources: reader of the source of a function, rewritten when needed.
    """

    def __init__(self, module: Any, equivalents: NumbaEquivalents,
                 sources: SourceReader = ParsedSource):
        """Start without any device function."""
        self._module = module
        self._equivalents = equivalents
        self._sources = sources
        self._device_functions = WeakCompilationCache()
        self._in_progress: Set[int] = set()

    def kernel(self, kernel: KernelSpec) -> Any:
        """Compile with ``jit`` of the numba module; only the options changed by the user are given.
        """
        decorator = self._module.jit(*_signatures(kernel), **kernel.options.changed())
        return decorator(self.rebind(kernel.py_func))

    def device_function(self, function: Any) -> Any:
        """Remember the functions being compiled, to recognize a recursion."""
        if id(function) in self._in_progress:
            raise UnigpuError(f"recursion between device functions ({function.py_func.__name__})")
        self._in_progress.add(id(function))
        try:
            return self._device_functions.get_or_compile(
                function, "device", lambda: self._compile_device_function(function))
        finally:
            self._in_progress.discard(id(function))

    def _compile_device_function(self, function: Any) -> Any:
        """Compile a device function with ``jit`` of the numba module.

        :param function: device function of unigpu.
        :return: the numba device function.
        """
        decorator = self._module.jit(*_signatures(function), device=True,
                                     **function.options.changed())
        return decorator(self.rebind(function.py_func))

    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Replace the values of the globals, or rewrite the source if this is not enough for numba.
        """
        namespaces = self._equivalents.namespaces_on_their_own(py_func)
        rebound = (self._rewrite(py_func, namespaces) if namespaces
                   else self._with_replaced_globals(py_func))
        return _with_metadata(rebound, py_func)

    def _with_replaced_globals(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Copy a function with the same bytecode, but with other globals and another closure.

        :param py_func: function written for unigpu.
        :return: the copy, which refers to numba.
        """
        environment = dict(py_func.__globals__)
        for name in code_names(py_func) & environment.keys():
            environment[name] = self.replacement(environment[name])
        closure = None
        if py_func.__closure__:
            closure = tuple(types.CellType(self.replacement(cell.cell_contents))
                            for cell in py_func.__closure__)
        return types.FunctionType(py_func.__code__, environment, py_func.__name__,
                                  py_func.__defaults__, closure)

    def _rewrite(self, py_func: Callable[..., Any], namespaces: Dict[str, str]
                 ) -> Callable[..., Any]:
        """Write ``cuda.shared.array`` instead of ``shared.array``...

        numba only types these primitives as attributes of its module: on their own, it refuses
        them (``Untyped global name 'shared'``).

        :param py_func: function written for unigpu.
        :param namespaces: names to rewrite (``{name: primitive}``).
        :return: function made from the rewritten source, which refers to numba.
        """
        source = self._source(py_func, namespaces)
        namespace = dict(source.environment)
        for name in (code_names(py_func) | set(py_func.__code__.co_freevars)) & \
                namespace.keys():
            namespace[name] = self.replacement(namespace[name])
        namespace[NUMBA_MODULE_NAME] = self._module
        tree = NamespaceRewriter(namespaces).visit(copy.deepcopy(source.tree))
        return source.rebuild(tree, namespace)

    def _source(self, py_func: Callable[..., Any], namespaces: Dict[str, str]
                ) -> FunctionSource:
        """Read the source of a function that must be rewritten.

        :param py_func: function written for unigpu.
        :param namespaces: names to rewrite, for the message of the error.
        :return: its source.
        :raises UnigpuError: if it is unavailable; the message says how to avoid the rewriting.
        """
        try:
            return self._sources(py_func)
        except UnigpuError as error:
            names = ", ".join(sorted(namespaces.values()))
            raise UnigpuError(
                f"{error}. numba needs it to rewrite {names}, imported on their own; "
                f"otherwise, write gpu.{min(namespaces.values())} (with import unigpu as gpu)"
            ) from None

    def replacement(self, value: Any) -> Any:
        """Replace the modules of unigpu and its device functions, then ask the equivalents."""
        if isinstance(value, types.ModuleType) and value.__name__ in _UNIGPU_MODULES:
            return self._module
        if getattr(value, "__unigpu_device__", False):
            return self.device_function(value)
        return self._equivalents.of(value)


def _signatures(function: Any) -> List[Any]:
    """Prepare the signatures for ``numba.jit``.

    :param function: kernel or device function of unigpu.
    :return: arguments of ``jit``: a list with several signatures counts as one argument.
    """
    raw = list(function.raw_signatures)
    return [raw] if len(raw) > 1 else raw


class NamespaceRewriter(ast.NodeTransformer, TreeRewriter):
    """``threadIdx.x`` → ``_ug_numba.threadIdx.x`` (``_ug_numba``: ``numba.cuda``).

    :param names: name in the kernel → name of the primitive (``{"sh": "shared"}``).
    """

    def __init__(self, names: Dict[str, str]):
        """Keep the names to rewrite."""
        self._names = names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Replace a name by the attribute of the numba module, where its value is read.

        :param node: the name.
        :return: the attribute, or the same node if the name is not to be rewritten.
        """
        primitive = self._names.get(node.id)
        if primitive is None or not isinstance(node.ctx, ast.Load):
            return node
        module = ast.Name(NUMBA_MODULE_NAME, ast.Load())
        return ast.copy_location(ast.Attribute(module, primitive, ast.Load()), node)


def _with_metadata(rebound: Callable[..., Any], py_func: Callable[..., Any]
                   ) -> Callable[..., Any]:
    """Name a copy like its original, for the messages of numba.

    :param rebound: copy, modified by this function.
    :param py_func: original function.
    :return: the copy.
    """
    rebound.__qualname__ = py_func.__qualname__
    rebound.__module__ = py_func.__module__
    rebound.__doc__ = py_func.__doc__
    return rebound
