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
        """Rewrite a node and its children.

        :param node: node of the tree, which may be modified.
        :return: node that replaces it, or the same one.
        """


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
        """Define a function from a rewritten tree.

        The decorators are dropped; the line numbers and the file name stay those of the original
        source, which errors (and tracebacks) designate.

        :param tree: rewritten copy of :attr:`tree`, modified by this method.
        :param namespace: global names of the function, where it is also defined.
        :return: the new function.
        :raises SyntaxError: if the rewritten code is not valid Python.
        """

    @abstractmethod
    def locate(self, node: Optional[ast.AST]) -> Optional[SourceLocation]:
        """Find the position of a node in the file of the function.

        :param node: node of the syntax tree.
        :return: file, line and function, ``None`` for a node without a line.
        """

    @abstractmethod
    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Build an error located on a node.

        :param message: text of the error.
        :param node: where the error is, ``None`` if it is not known.
        :return: the error, to be raised by the caller.
        """

    @abstractmethod
    def lookup(self, name: str) -> Any:
        """Find the value of a global, closure or built-in name.

        :param name: name read by the function.
        :return: its value; :meth:`is_missing` tells whether there is one.
        """

    @staticmethod
    def is_missing(value: Any) -> bool:
        """Tell whether :meth:`lookup` found nothing.

        :param value: what it returned.
        :return: true if the name has no value, false even for ``None``.
        """
        return value is _MISSING


class SourceReader(Protocol):
    """Reader of the source of a function (:class:`ParsedSource`)."""

    def __call__(self, py_func: Callable[..., Any]) -> FunctionSource:
        """Read the source of a function.

        :param py_func: Python function.
        :return: its source and its environment.
        :raises UnigpuError: if its source code cannot be read.
        """


class ParsedSource(FunctionSource):
    """Source of a function read from its file, with its environment.

    The environment (global variables of the module and closure variables) is frozen when it is
    built, as numba does at compile time.

    :param py_func: function to read.
    :raises TranslationError: if the source cannot be found or if the signature uses unsupported
        parameters (``*args``, default values...).
    """

    def __init__(self, py_func: Callable[..., Any]):
        """Parse the source, copy the environment, then list the parameters and the assigned names.
        """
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
        """Parse the source of a function, whatever its indentation in its file.

        :param py_func: function to read.
        :return: name of the file, number of the first line, and syntax tree.
        :raises TranslationError: if the source cannot be found, or is not that of a ``def``.
        """
        lines, firstline, filename = _source_lines(py_func)
        module = ast.parse(textwrap.dedent("".join(lines)))
        functions = [n for n in module.body if isinstance(n, ast.FunctionDef)]
        if not functions:
            raise TranslationError(f"{py_func.__name__} is not a plain Python function")
        return filename, firstline, functions[0]

    @staticmethod
    def _environment(py_func: Callable[..., Any]) -> Dict[str, Any]:
        """Copy the global variables of a function, then its closure variables, which hide them.

        :param py_func: function to read.
        :return: value of each name.
        """
        env = dict(py_func.__globals__)
        if py_func.__closure__:
            for name, cell in zip(py_func.__code__.co_freevars, py_func.__closure__):
                env[name] = cell.cell_contents
        return env

    def _parameters(self) -> Tuple[str, ...]:
        """List the parameters of the function.

        :return: their names.
        :raises TranslationError: if one of them is not plain and positional.
        """
        args = self.tree.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs:
            raise self.error("the parameters of a kernel must be plain positional "
                             "parameters (no *args, **kwargs or default value)",
                             self.tree)
        return tuple(a.arg for a in args.args)

    @property
    def body(self) -> List[ast.stmt]:
        """Statements of the parsed function, its docstring included."""
        return self.tree.body

    def rebuild(self, tree: ast.FunctionDef, namespace: Dict[str, Any]) -> Callable[..., Any]:
        """Compile the tree with the line numbers of the file, then execute the definition."""
        tree.decorator_list = []
        ast.increment_lineno(tree, self.firstline - 1)
        module = ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))
        exec(compile(module, self.filename, "exec"), namespace)
        return namespace[tree.name]

    def locate(self, node: Optional[ast.AST]) -> Optional[SourceLocation]:
        """Add the first line of the function to that of the node, counted from the function."""
        if node is None or not hasattr(node, "lineno"):
            return None
        return SourcePosition(self.filename, self.firstline + node.lineno - 1, self.name)

    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Locate the error with :meth:`locate`."""
        return TranslationError(message, self.locate(node))

    def lookup(self, name: str) -> Any:
        """Search the environment, then the built-in names."""
        if name in self.environment:
            return self.environment[name]
        return getattr(builtins, name, _MISSING)


def _source_lines(py_func: Callable[..., Any]) -> Tuple[List[str], int, str]:
    """Read the lines of a function.

    :param py_func: function to read.
    :return: the lines, the number of the first one, and the name of the file.
    :raises TranslationError: if the source cannot be found.
    """
    try:
        lines, firstline = inspect.getsourcelines(py_func)
        return lines, firstline, inspect.getsourcefile(py_func) or "<unknown>"
    except (OSError, TypeError) as exc:
        raise TranslationError(
            f"source code of {py_func.__name__}() not found: a kernel must be "
            "defined in a .py file or in a notebook cell") from exc
