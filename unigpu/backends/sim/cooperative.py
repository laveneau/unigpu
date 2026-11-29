"""Rewriting of kernels as generators: one per GPU thread, without system threads.

A kernel containing barriers is rewritten (once, then cached) as a
**generator**: each ``syncthreads()`` becomes a ``yield`` that gives control
back to the simulator, each call of a device function with barriers becomes
a ``yield from``. The simulator advances every thread of the block up to the
next barrier of the block, then resumes them together
(see ``cooperative_block.py``).

Advantages over one system thread per GPU thread:

* works where threads do not exist (Pyodide: JupyterLite, iPad apps based on
  WebAssembly...);
* deterministic execution, reproducible from one launch to the next;
* detection of **divergent** barriers (threads of the same block stopped at
  different barriers), which hang a real GPU or make its results wrong.
"""

from __future__ import annotations

import ast
import copy
import functools
import inspect
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Set

from ... import lang
from ...compiler.source import FunctionSource, ParsedSource, SourceReader, TreeRewriter
from ...errors import UnigpuError
from .analysis import uses_barrier
from .barrier_requests import WARP_BARRIER, barrier_request

#: Name, in the rewritten code, of the function that builds a barrier request.
REQUEST_FUNCTION = "_ug_barrier_request"

_BARRIER_KINDS = {
    id(lang.syncthreads): (lang.syncthreads, "syncthreads"),
    id(lang.syncthreads_count): (lang.syncthreads_count, "syncthreads_count"),
    id(lang.syncthreads_and): (lang.syncthreads_and, "syncthreads_and"),
    id(lang.syncthreads_or): (lang.syncthreads_or, "syncthreads_or"),
    id(lang.syncwarp): (lang.syncwarp, WARP_BARRIER),
}
_MISSING = object()


class CooperativeUnavailableError(UnigpuError):
    """The kernel cannot be run cooperatively (source missing...)."""


class BarrierRewriter(ast.NodeTransformer, TreeRewriter):
    """Replace barriers with ``yield`` and calls of device functions with barriers
    with ``yield from`` (on their generator version).

    :param source: source of the rewritten function (to resolve names).
    :param generator_name: gives the name, in the namespace of the rewritten
        code, of the generator version of a device function.
    """

    def __init__(self, source: FunctionSource, generator_name: Callable[[Any], Optional[str]]):
        self._source = source
        self._generator_name = generator_name

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        target = self._resolve(node.func)
        barrier = _BARRIER_KINDS.get(id(target))
        if barrier is not None and barrier[0] is target:
            return self._barrier(node, barrier[1])
        name = self._generator_name(target)
        if name is None:
            return node
        call = ast.Call(ast.Name(name, ast.Load()), node.args, node.keywords)
        return ast.copy_location(ast.YieldFrom(call), node)

    def _barrier(self, node: ast.Call, kind: str) -> ast.AST:
        predicate = node.args[0] if node.args else ast.Constant(None)
        line = self._source.firstline + node.lineno - 1
        request = ast.Call(ast.Name(REQUEST_FUNCTION, ast.Load()),
                           [ast.Constant(kind), predicate, ast.Constant(line)], [])
        return ast.copy_location(ast.Yield(request), node)

    def _resolve(self, node: ast.AST) -> Any:
        """Object designated by ``node`` if it is known without running the kernel."""
        if isinstance(node, ast.Name):
            if node.id in self._source.assigned_names:
                return _MISSING  # local variable
            return self._source.lookup(node.id)
        if isinstance(node, ast.Attribute):
            base = self._resolve(node.value)
            return _MISSING if base is _MISSING else getattr(base, node.attr, _MISSING)
        return _MISSING


class BarrierCompiler(ABC):
    """Rewriting of the kernels with barriers, for the threads to advance together."""

    @abstractmethod
    def compile(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Generator version of ``py_func``: each barrier becomes a ``yield``.

        :raises CooperativeUnavailableError: if the source cannot be found, if
            a barrier is in a construct where ``yield`` is forbidden, or in
            case of recursion.
        """


class CooperativeCompiler(BarrierCompiler):
    """Build (and cache) the generator version of kernels with barriers.

    :param sources: reading of the source of a function.
    """

    def __init__(self, sources: SourceReader = ParsedSource) -> None:
        self._sources = sources
        self._cache: weakref.WeakKeyDictionary[Callable, Callable] = \
            weakref.WeakKeyDictionary()
        self._in_progress: Set[int] = set()

    def compile(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        cached = self._cache.get(py_func)
        if cached is None:
            cached = self._cache[py_func] = self._built_once(py_func)
        return cached

    def _built_once(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Generator version of ``py_func``, refusing a recursion."""
        if id(py_func) in self._in_progress:
            raise CooperativeUnavailableError("recursion between functions with barriers")
        self._in_progress.add(id(py_func))
        try:
            return self._build(py_func)
        finally:
            self._in_progress.discard(id(py_func))

    def _build(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        source = self._source_of(py_func)
        namespace: Dict[str, Any] = {**source.environment, REQUEST_FUNCTION: barrier_request}
        rewriter = BarrierRewriter(source, functools.partial(self._device_generator,
                                                             namespace=namespace))
        generator = _rebuilt(source, rewriter.visit(copy.deepcopy(source.tree)), namespace)
        if not inspect.isgeneratorfunction(generator):
            raise CooperativeUnavailableError("barrier not found in the source")
        return generator

    def _source_of(self, py_func: Callable[..., Any]) -> FunctionSource:
        try:
            return self._sources(py_func)
        except UnigpuError as error:
            raise CooperativeUnavailableError(str(error)) from None

    def _device_generator(self, target: Any, namespace: Dict[str, Any]) -> Optional[str]:
        """Name of the generator version of a device function with barriers (else ``None``)."""
        if not getattr(target, "__unigpu_device__", False) or not uses_barrier(target.py_func):
            return None
        name = f"_ug_generator_{target.py_func.__name__}_{id(target)}"
        namespace[name] = self.compile(target.py_func)
        return name


def _rebuilt(source: FunctionSource, tree: Any,
             namespace: Dict[str, Any]) -> Callable[..., Any]:
    """Function of the rewritten ``tree``.

    :raises CooperativeUnavailableError: where ``yield`` is forbidden (comprehension...).
    """
    try:
        return source.rebuild(tree, namespace)
    except SyntaxError as error:
        raise CooperativeUnavailableError(str(error)) from None
