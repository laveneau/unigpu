"""Access to the source code of a Python function to translate."""

from __future__ import annotations

import ast
import builtins
import inspect
import textwrap
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Protocol, Tuple

from ..errors import SourceLocation, SourcePosition, TranslationError

_MISSING = object()


class TreeRewriter(ABC):
    """Rewriting of the syntax tree of a function, before it is rebuilt."""

    @abstractmethod
    def visit(self, node: ast.AST) -> ast.AST:
        """Rewritten version of ``node`` (and of its children)."""


class FunctionSource(ABC):
    """Syntax tree, environment and error location of a function to translate."""

    py_func: Callable[..., Any]
    name: str
    filename: str
    firstline: int
    tree: ast.FunctionDef
    environment: Dict[str, Any]
    param_names: Tuple[str, ...]
    assigned_names: FrozenSet[str]

    @property
    @abstractmethod
    def body(self) -> List[ast.stmt]:
        """Statements of the body of the function."""

    @abstractmethod
    def rebuild(self, tree: ast.FunctionDef, namespace: Dict[str, Any]) -> Callable[..., Any]:
        """Function defined by ``tree`` (a rewritten copy of :attr:`tree`) in ``namespace``.

        The decorators are dropped; the line numbers and the file name stay
        those of the original source, which errors (and tracebacks) designate.

        :raises SyntaxError: if the rewritten code is not valid Python.
        """

    @abstractmethod
    def locate(self, node: Optional[ast.AST]) -> Optional[SourceLocation]:
        """Position (file, line, function) of a node of the syntax tree."""

    @abstractmethod
    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Build a :class:`TranslationError` located on ``node``."""

    @abstractmethod
    def lookup(self, name: str) -> Any:
        """Value of a global, closure or built-in name; ``_MISSING`` otherwise."""

    @staticmethod
    def is_missing(value: Any) -> bool:
        """True if :meth:`lookup` found nothing."""
        return value is _MISSING


class SourceReader(Protocol):
    """Reader of the source of a function (:class:`ParsedSource`)."""

    def __call__(self, py_func: Callable[..., Any]) -> FunctionSource:
        """Source of ``py_func``.

        :raises UnigpuError: if its source code cannot be read.
        """


class ParsedSource(FunctionSource):
    """Source of a function read from its file, with its environment.

    The environment (global variables of the module and closure variables)
    is frozen when it is built, as numba does at compile time.

    :raises TranslationError: if the source cannot be found or if the
        signature uses unsupported parameters (``*args``, default values...).
    """

    def __init__(self, py_func: Callable[..., Any]):
        self.py_func = py_func
        self.name = py_func.__name__
        self.filename, self.firstline, self.tree = self._parse(py_func)
        self.environment = self._environment(py_func)
        self.param_names = self._parameters()
        self.assigned_names = frozenset(
            node.id for node in ast.walk(self.tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))

    @staticmethod
    def _parse(py_func: Callable[..., Any]) -> Tuple[str, int, ast.FunctionDef]:
        lines, firstline, filename = _source_lines(py_func)
        module = ast.parse(textwrap.dedent("".join(lines)))
        functions = [n for n in module.body if isinstance(n, ast.FunctionDef)]
        if not functions:
            raise TranslationError(f"{py_func.__name__} is not a plain Python function")
        return filename, firstline, functions[0]

    @staticmethod
    def _environment(py_func: Callable[..., Any]) -> Dict[str, Any]:
        env = dict(py_func.__globals__)
        if py_func.__closure__:
            for name, cell in zip(py_func.__code__.co_freevars, py_func.__closure__):
                env[name] = cell.cell_contents
        return env

    def _parameters(self) -> Tuple[str, ...]:
        args = self.tree.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs:
            raise self.error("the parameters of a kernel must be plain positional "
                             "parameters (no *args, **kwargs or default value)",
                             self.tree)
        return tuple(a.arg for a in args.args)

    @property
    def body(self) -> List[ast.stmt]:
        return self.tree.body

    def rebuild(self, tree: ast.FunctionDef, namespace: Dict[str, Any]) -> Callable[..., Any]:
        tree.decorator_list = []
        ast.increment_lineno(tree, self.firstline - 1)
        module = ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))
        exec(compile(module, self.filename, "exec"), namespace)
        return namespace[tree.name]

    def locate(self, node: Optional[ast.AST]) -> Optional[SourceLocation]:
        if node is None or not hasattr(node, "lineno"):
            return None
        return SourcePosition(self.filename, self.firstline + node.lineno - 1, self.name)

    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        return TranslationError(message, self.locate(node))

    def lookup(self, name: str) -> Any:
        if name in self.environment:
            return self.environment[name]
        return getattr(builtins, name, _MISSING)


def _source_lines(py_func: Callable[..., Any]) -> Tuple[List[str], int, str]:
    """Lines of the source of ``py_func``, number of the first one, and name of its file.

    :raises TranslationError: if the source cannot be found.
    """
    try:
        lines, firstline = inspect.getsourcelines(py_func)
        return lines, firstline, inspect.getsourcefile(py_func) or "<unknown>"
    except (OSError, TypeError) as exc:
        raise TranslationError(
            f"source code of {py_func.__name__}() not found: a kernel must be "
            "defined in a .py file or in a notebook cell") from exc
