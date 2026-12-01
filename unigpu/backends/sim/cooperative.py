"""Rewriting of kernels as generators: one per GPU thread, without system threads.

A kernel containing barriers, or ``while`` loops whose progress is followed
(see ``loops.py``), is rewritten (once, then cached) as a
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
  different barriers) and of **deadlocks**, which hang a real GPU or make its
  results wrong.
"""

from __future__ import annotations

import ast
import copy
import functools
import inspect
import tokenize
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Protocol, Set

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

#: Errors of the reading of a source: not found, not that of a plain function (a lambda
#: within an expression...), or a variable of an enclosing function without value.
_UNREADABLE = (UnigpuError, SyntaxError, ValueError, tokenize.TokenError)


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
        """Prepare the rewriting of a single function."""
        self._source = source
        self._generator_name = generator_name

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Rewrite the arguments of a call, then the call itself if it can stop.

        :param node: call of any function.
        :return: a ``yield``, a ``yield from`` or the same call.
        """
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
        """Make the ``yield`` that replaces a barrier.

        :param node: call of the primitive.
        :param kind: name of the primitive.
        :return: the ``yield`` of its request, at the same line.
        """
        predicate = node.args[0] if node.args else ast.Constant(None)
        line = self._source.firstline + node.lineno - 1
        request = ast.Call(ast.Name(REQUEST_FUNCTION, ast.Load()),
                           [ast.Constant(kind), predicate, ast.Constant(line)], [])
        return ast.copy_location(ast.Yield(request), node)

    def _resolve(self, node: ast.AST) -> Any:
        """Find the object that an expression designates, if it is known without running the kernel.

        :param node: name, attribute or any other expression.
        :return: the object, or ``_MISSING`` if it is not known.
        """
        if isinstance(node, ast.Name):
            if node.id in self._source.assigned_names:
                return _MISSING  # local variable
            return self._source.lookup(node.id)
        if isinstance(node, ast.Attribute):
            base = self._resolve(node.value)
            return _MISSING if base is _MISSING else getattr(base, node.attr, _MISSING)
        return _MISSING


class BarrierCompiler(ABC):
    """Rewriting of the kernels that stop, for the threads to advance together."""

    @abstractmethod
    def compile(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Make the generator version of a function: each barrier becomes a ``yield``.

        :param py_func: Python function of the kernel.
        :return: the generator function, with the same parameters.
        :raises CooperativeUnavailableError: if it never stops, if its source cannot be found, if
            a barrier is in a construct where ``yield`` is forbidden, if its loops cannot be
            rewritten, or in case of recursion.
        """


class LoopRewriting(Protocol):
    """Makes the rewriter of the loops of a function (see ``loops.py``)."""

    def __call__(self, source: FunctionSource) -> TreeRewriter:
        """Make the rewriter of the loops of a function, whose barriers are already rewritten.

        :param source: source of the function.
        :return: the rewriter, to apply to the tree that the barriers have left.
        """


class CooperativeCompiler(BarrierCompiler):
    """Build (and cache) the generator version of the kernels that stop.

    :param loops: rewriting of the loops, once the barriers are rewritten.
    :param sources: reading of the source of a function.
    """

    def __init__(self, loops: LoopRewriting, sources: SourceReader = ParsedSource) -> None:
        """Start without any result; a function no longer used disappears from the caches."""
        self._loops = loops
        self._sources = sources
        self._cache: weakref.WeakKeyDictionary[Callable, Callable] = \
            weakref.WeakKeyDictionary()
        self._refusals: weakref.WeakKeyDictionary[Callable, str] = weakref.WeakKeyDictionary()
        self._in_progress: Set[int] = set()

    def compile(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Remember the generator versions, and the reasons of the refusals too."""
        if py_func in self._refusals:
            raise CooperativeUnavailableError(self._refusals[py_func])
        cached = self._cache.get(py_func)
        if cached is None:
            cached = self._cache[py_func] = self._built_once(py_func)
        return cached

    def _built_once(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Build a generator version, refusing a recursion.

        :param py_func: function that is not in the caches.
        :return: its generator version.
        :raises CooperativeUnavailableError: if it is already being built (recursion), or if it
            cannot be built: the reason is then remembered.
        """
        if id(py_func) in self._in_progress:
            raise CooperativeUnavailableError("recursion between functions with barriers")
        self._in_progress.add(id(py_func))
        try:
            return self._build(py_func)
        except CooperativeUnavailableError as error:
            self._refusals[py_func] = str(error)
            raise
        finally:
            self._in_progress.discard(id(py_func))

    def _build(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Rewrite the barriers, then the loops, and run the new source.

        :param py_func: function to rewrite.
        :return: its generator version.
        :raises CooperativeUnavailableError: if it cannot be rewritten, or if it never stops.
        """
        source = self._source_of(py_func)
        namespace: Dict[str, Any] = {**source.environment, REQUEST_FUNCTION: barrier_request}
        barriers = BarrierRewriter(source, functools.partial(self._device_generator,
                                                             namespace=namespace))
        tree = barriers.visit(copy.deepcopy(source.tree))
        generator = _rebuilt(source, self._loops(source).visit(tree), namespace)
        if not inspect.isgeneratorfunction(generator):
            raise CooperativeUnavailableError("barrier not found in the source")
        return generator

    def _source_of(self, py_func: Callable[..., Any]) -> FunctionSource:
        """Read the source of a function.

        :param py_func: function to rewrite.
        :return: its source.
        :raises CooperativeUnavailableError: if it cannot be read.
        """
        try:
            return self._sources(py_func)
        except _UNREADABLE as error:
            raise CooperativeUnavailableError(str(error)) from None

    def _device_generator(self, target: Any, namespace: Dict[str, Any]) -> Optional[str]:
        """Make the generator version of a device function available to the rewritten code.

        :param target: object called by the kernel.
        :param namespace: names of the rewritten code, to which the function is added.
        :return: its name there, or ``None`` if the object can be called as it is.
        """
        if not getattr(target, "__unigpu_device__", False):
            return None
        generator = self._device_version(target.py_func)
        if generator is None:
            return None
        name = f"_ug_generator_{target.py_func.__name__}_{id(target)}"
        namespace[name] = generator
        return name

    def _device_version(self, py_func: Callable[..., Any]) -> Optional[Callable[..., Any]]:
        """Make the generator version of a device function.

        :param py_func: Python function of the device function.
        :return: its generator version, or ``None`` if it can be called as it is.
        :raises CooperativeUnavailableError: if it cannot, because it uses a barrier, or because
            it is recursive: its generator version, which has its name, would be called in its
            place.
        """
        try:
            return self.compile(py_func)
        except CooperativeUnavailableError:
            if id(py_func) in self._in_progress or uses_barrier(py_func):
                raise
            return None


def _rebuilt(source: FunctionSource, tree: Any,
             namespace: Dict[str, Any]) -> Callable[..., Any]:
    """Make a function from its rewritten tree.

    :param source: source of the original function.
    :param tree: its rewritten tree.
    :param namespace: names that the new code uses.
    :return: the new function.
    :raises CooperativeUnavailableError: where ``yield`` is forbidden (comprehension...).
    """
    try:
        return source.rebuild(tree, namespace)
    except SyntaxError as error:
        raise CooperativeUnavailableError(str(error)) from None
