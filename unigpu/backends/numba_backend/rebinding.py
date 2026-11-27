"""Rewriting of a unigpu kernel for numba's compiler (``unigpu`` → ``numba.cuda``)."""

from __future__ import annotations

import ast
import copy
import types
from typing import Any, Callable, Dict, List, Set

from ... import lang
from ...compiler.source import ParsedSource, TreeRewriter
from ...core.cache import WeakCompilationCache
from ...core.code import code_names, loaded_names, referenced
from ...core.driver import KernelSpec
from ...errors import UnigpuError
from .simulator import simulator_objects, add_missing_types, is_cuda_simulator


#: Modules whose contents are replaced by ``numba.cuda`` in kernels.
_UNIGPU_MODULES = frozenset({"unigpu", "unigpu.lang", "unigpu.lang.stubs"})

#: Primitives that numba only knows as attributes of its module (``cuda.threadIdx``,
#: ``cuda.shared``...), by the identity of the unigpu object.
_MODULE_ATTRIBUTES = {
    id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
    if isinstance(getattr(lang, name), (lang.GeometryStub, lang.Namespace))}

#: Name, in a rewritten kernel, of the numba module (``numba.cuda`` or ``numba.hip``).
NUMBA_MODULE_NAME = "_ug_numba"


class KernelRebinder:
    """Prepare a unigpu function for numba's compiler.

    :param module: ``numba.cuda`` or ``numba.hip``.
    """

    def __init__(self, module: Any):
        self._module = module
        # numba's simulator runs Python: the primitives work there even on their own
        self._rewrites_namespaces = not is_cuda_simulator(module)
        if is_cuda_simulator(module):
            self._objects = simulator_objects()
            self._attributes_only: Dict[int, str] = {}
        else:
            add_missing_types(module)
            self._objects = {id(getattr(lang, name)): getattr(module, name)
                             for name in lang.PRIMITIVE_NAMES if hasattr(module, name)}
            # numba types its stubs (classes: cuda.syncthreads, hip.shared...) as
            # attributes of its module; numba-hip, unlike numba-cuda, not on their own
            self._attributes_only = {
                id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
                if id(getattr(lang, name)) in _MODULE_ATTRIBUTES
                or isinstance(getattr(module, name, None), type)}
        self._device_functions = WeakCompilationCache()
        self._in_progress: Set[int] = set()

    def kernel(self, kernel: KernelSpec) -> Any:
        """numba dispatcher of the kernel."""
        decorator = self._module.jit(*self._signatures(kernel), **kernel.options.changed())
        return decorator(self.rebind(kernel.py_func))

    def device_function(self, function: Any) -> Any:
        """numba device function (compiled once per function)."""
        if id(function) in self._in_progress:
            raise UnigpuError(f"recursion between device functions ({function.py_func.__name__})")
        self._in_progress.add(id(function))
        try:
            return self._device_functions.get_or_compile(function, "device", lambda: (
                self._module.jit(*self._signatures(function), device=True,
                                 **function.options.changed())(self.rebind(function.py_func))))
        finally:
            self._in_progress.discard(id(function))

    @staticmethod
    def _signatures(function: Any) -> List[Any]:
        raw = list(function.raw_signatures)
        return [raw] if len(raw) > 1 else raw

    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Copy of ``py_func`` whose globals in use point to numba."""
        namespaces = self._namespaces_on_their_own(py_func)
        if namespaces:
            return _with_metadata(self._rewrite(py_func, namespaces), py_func)
        environment = dict(py_func.__globals__)
        for name in code_names(py_func) & environment.keys():
            environment[name] = self.replacement(environment[name])
        closure = None
        if py_func.__closure__:
            closure = tuple(types.CellType(self.replacement(cell.cell_contents))
                            for cell in py_func.__closure__)
        rebound = types.FunctionType(py_func.__code__, environment, py_func.__name__,
                                     py_func.__defaults__, closure)
        return _with_metadata(rebound, py_func)

    def _namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Names read by ``py_func`` that designate ``threadIdx``, ``shared``,
        ``syncthreads``... imported on their own (``from unigpu import shared``), which
        numba only types as attributes of its module: ``{name: primitive}``."""
        if not self._rewrites_namespaces:
            return {}
        found = {}
        for name in loaded_names(py_func):
            value = referenced(py_func, name)
            primitive = self._attributes_only.get(id(value))
            if primitive is not None and value is getattr(lang, primitive):
                found[name] = primitive
        return found

    def _rewrite(self, py_func: Callable[..., Any], namespaces: Dict[str, str]
                 ) -> Callable[..., Any]:
        """Version of ``py_func`` where ``shared.array`` becomes ``cuda.shared.array``...

        numba only types these primitives as attributes of its module: on
        their own, it refuses them (``Untyped global name 'shared'``).
        """
        try:
            source = ParsedSource(py_func)
        except UnigpuError as error:
            names = ", ".join(sorted(namespaces.values()))
            raise UnigpuError(
                f"{error}. numba needs it to rewrite {names}, imported on their own; "
                f"otherwise, write gpu.{min(namespaces.values())} (with import unigpu as gpu)"
            ) from None
        namespace = dict(source.environment)
        for name in (code_names(py_func) | set(py_func.__code__.co_freevars)) & \
                namespace.keys():
            namespace[name] = self.replacement(namespace[name])
        namespace[NUMBA_MODULE_NAME] = self._module
        tree = NamespaceRewriter(namespaces).visit(copy.deepcopy(source.tree))
        return source.rebuild(tree, namespace)

    def replacement(self, value: Any) -> Any:
        """numba equivalent of an object referenced by a kernel."""
        if isinstance(value, types.ModuleType) and value.__name__ in _UNIGPU_MODULES:
            return self._module
        if getattr(value, "__unigpu_device__", False):
            return self.device_function(value)
        return self._objects.get(id(value), value)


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
