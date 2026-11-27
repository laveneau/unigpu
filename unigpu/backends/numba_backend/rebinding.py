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
        """numba dispatcher of the kernel."""

    @abstractmethod
    def device_function(self, function: Any) -> Any:
        """numba device function (compiled once per function)."""

    @abstractmethod
    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Copy of ``py_func`` whose globals in use point to numba."""

    @abstractmethod
    def replacement(self, value: Any) -> Any:
        """numba equivalent of an object referenced by a kernel."""


def rebinder_for(module: Any) -> KernelRebinder:
    """Rebinder to ``module``: ``numba.cuda``, ``numba.hip`` or numba's simulator."""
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
        self._module = module
        self._equivalents = equivalents
        self._sources = sources
        self._device_functions = WeakCompilationCache()
        self._in_progress: Set[int] = set()

    def kernel(self, kernel: KernelSpec) -> Any:
        decorator = self._module.jit(*_signatures(kernel), **kernel.options.changed())
        return decorator(self.rebind(kernel.py_func))

    def device_function(self, function: Any) -> Any:
        if id(function) in self._in_progress:
            raise UnigpuError(f"recursion between device functions ({function.py_func.__name__})")
        self._in_progress.add(id(function))
        try:
            return self._device_functions.get_or_compile(
                function, "device", lambda: self._compile_device_function(function))
        finally:
            self._in_progress.discard(id(function))

    def _compile_device_function(self, function: Any) -> Any:
        decorator = self._module.jit(*_signatures(function), device=True,
                                     **function.options.changed())
        return decorator(self.rebind(function.py_func))

    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        namespaces = self._equivalents.namespaces_on_their_own(py_func)
        rebound = (self._rewrite(py_func, namespaces) if namespaces
                   else self._with_replaced_globals(py_func))
        return _with_metadata(rebound, py_func)

    def _with_replaced_globals(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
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
        """Version of ``py_func`` where ``shared.array`` becomes ``cuda.shared.array``...

        numba only types these primitives as attributes of its module: on
        their own, it refuses them (``Untyped global name 'shared'``).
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
        try:
            return self._sources(py_func)
        except UnigpuError as error:
            names = ", ".join(sorted(namespaces.values()))
            raise UnigpuError(
                f"{error}. numba needs it to rewrite {names}, imported on their own; "
                f"otherwise, write gpu.{min(namespaces.values())} (with import unigpu as gpu)"
            ) from None

    def replacement(self, value: Any) -> Any:
        if isinstance(value, types.ModuleType) and value.__name__ in _UNIGPU_MODULES:
            return self._module
        if getattr(value, "__unigpu_device__", False):
            return self.device_function(value)
        return self._equivalents.of(value)


def _signatures(function: Any) -> List[Any]:
    """Signatures given to ``numba.jit``: one, or the list of several."""
    raw = list(function.raw_signatures)
    return [raw] if len(raw) > 1 else raw


class NamespaceRewriter(ast.NodeTransformer, TreeRewriter):
    """``threadIdx.x`` → ``_ug_numba.threadIdx.x`` (``_ug_numba``: ``numba.cuda``).

    :param names: name in the kernel → name of the primitive (``{"sh": "shared"}``).
    """

    def __init__(self, names: Dict[str, str]):
        self._names = names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        primitive = self._names.get(node.id)
        if primitive is None or not isinstance(node.ctx, ast.Load):
            return node
        module = ast.Name(NUMBA_MODULE_NAME, ast.Load())
        return ast.copy_location(ast.Attribute(module, primitive, ast.Load()), node)


def _with_metadata(rebound: Callable[..., Any], py_func: Callable[..., Any]
                   ) -> Callable[..., Any]:
    rebound.__qualname__ = py_func.__qualname__
    rebound.__module__ = py_func.__module__
    rebound.__doc__ = py_func.__doc__
    return rebound
