"""Check the rules of clean code of docs/architecture.md on the sources of unigpu.

Reports, as JSON on standard output::

    {"without_interface": [...], "long_classes": [...], "long_functions": [...],
     "many_parameters": [...], "undocumented": [...], "undescribed": [...],
     "unknown_parameters": [...]}

each entry being ``"path:line name (measure)"``:

* the classes that realize no interface: neither an interface themselves (an
  abstract class, a ``Protocol``) nor derived from one, of the project or of
  the standard library (``Sequence``, ``AbstractContextManager``...). The
  errors and the enumerations follow the language: their contract is their
  base class;
* the classes longer than ``MAX_CLASS_LINES`` lines (their docstrings and
  those of their methods excluded);
* the functions whose body (docstrings excluded) is longer than
  ``MAX_FUNCTION_LINES`` lines;
* the functions with more than ``MAX_PARAMETERS`` parameters (``self`` and
  ``cls`` excluded), except the functions of numba-cuda's API (``NUMBA_API``)
  whose body is a single line that delegates;
* the docstrings that are missing, incomplete or wrong about the parameters
  (see ``docstring_rules.py``).

    python tests/tools/check_clean_code.py [--strict] [--docstrings-only] [paths...]

``--strict`` (CI): exit code 1 if a rule is broken. ``--docstrings-only``
(CI, for the examples): only the rules of the docstrings.
"""

import argparse
import ast
import builtins
import collections.abc
import contextlib
import enum
import inspect
import json
import numbers
import sys
from pathlib import Path

import docstring_rules

ROOT = Path(__file__).resolve().parents[2]

MAX_CLASS_LINES = 100
MAX_FUNCTION_LINES = 10
MAX_PARAMETERS = 3

_INTERFACE_BASES = {"ABC", "Protocol"}
_ENUMERATIONS = {name for name, value in vars(enum).items()
                 if isinstance(value, type) and issubclass(value, enum.Enum)}
#: Abstract classes of the standard library (``typing`` gives them the same names).
_LANGUAGE_INTERFACES = {name for module in (collections.abc, contextlib, numbers)
                        for name, value in vars(module).items()
                        if isinstance(value, type) and inspect.isabstract(value)}

#: Nodes that can have a docstring, the modules excluded.
_DOCUMENTABLE = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

#: Functions whose signature is that of numba-cuda, by file.
NUMBA_API = {
    "unigpu/api.py": {"to_device", "device_array"},
    "unigpu/dispatcher.py": {"configure", "forall"},
    "unigpu/lang/stubs.py": {"atomic_cas"},
}


def parse(paths):
    """``{path: module tree}`` of the Python files under ``paths``."""
    files = []
    for path in map(Path, paths):
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return {str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f): ast.parse(
        f.read_text(encoding="utf-8")) for f in files}


def classes_of(trees):
    """``{name: (path, node)}`` of every class (the last one wins for a repeated name)."""
    return {node.name: (path, node) for path, tree in trees.items()
            for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def _base_names(node):
    return [ast.unparse(base).split(".")[-1].split("[")[0] for base in node.bases]


def _is_abstract(node):
    return any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
               and any(ast.unparse(d).endswith("abstractmethod") for d in item.decorator_list)
               for item in node.body)


def is_interface(node):
    """An abstract class or a ``Protocol``."""
    return _is_abstract(node) or bool(_INTERFACE_BASES & set(_base_names(node)))


def _realizes_the_language(node):
    """Derived from an abstract class of the standard library."""
    return bool(_LANGUAGE_INTERFACES & set(_base_names(node)))


def realizes_an_interface(node, classes, seen=frozenset()):
    """Is ``node`` an interface, an error or an enumeration, or derived from one
    of the project?"""
    if is_interface(node) or _realizes_the_language(node) or _follows_the_language(node):
        return True
    bases = [classes[name][1] for name in _base_names(node)
             if name in classes and name not in seen]
    return any(realizes_an_interface(base, classes, seen | {node.name}) for base in bases)


def _follows_the_language(node):
    """Derived from an exception or an enumeration of Python."""
    return any(name in _ENUMERATIONS or _is_builtin_exception(name)
               for name in _base_names(node))


def _is_builtin_exception(name):
    value = getattr(builtins, name, None)
    return isinstance(value, type) and issubclass(value, BaseException)


def _is_documented(node):
    """Can ``node`` have a docstring, and does it have one?"""
    return isinstance(node, _DOCUMENTABLE) and ast.get_docstring(node) is not None


def _lines(first, last):
    """Lines from the beginning of the node ``first`` to the end of ``last``."""
    return last.end_lineno - first.lineno + 1


def _docstring_lines(node):
    """Lines of the docstrings of ``node`` and of the definitions that it contains."""
    docstrings = [item.body[0] for item in ast.walk(node) if _is_documented(item)]
    return sum(_lines(text, text) for text in docstrings)


def class_lines(node):
    """Lines of a class, its docstrings and those of its methods excluded."""
    return _lines(node, node) - _docstring_lines(node)


def body_lines(node):
    """Lines of the body of a function, its docstring and those of its nested
    functions excluded."""
    body = node.body[1:] if _is_documented(node) else node.body
    return _lines(body[0], body[-1]) - sum(map(_docstring_lines, body)) if body else 0


def parameters(node):
    """Named parameters of a function, ``self`` and ``cls`` excluded."""
    arguments = node.args
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]]
    return [name for name in names if name not in ("self", "cls")]


DOCSTRING_RULES = docstring_rules.RULES
RULES = ("without_interface", "long_classes", "long_functions", "many_parameters",
         *DOCSTRING_RULES)


def check(paths, rules=RULES):
    """Report of the ``rules`` broken in ``paths``."""
    trees = parse(paths)
    report = {rule: [] for rule in rules}
    for rule, location, finding in (*_code_findings(trees), *docstring_rules.findings(trees)):
        if rule in report:
            report[rule].append(f"{location} {finding}")
    return report


def _code_findings(trees):
    """``(rule, "path:line", description)`` of each broken rule, the docstrings excluded."""
    classes = classes_of(trees)
    for path, tree in trees.items():
        for node in ast.walk(tree):
            for rule, finding in findings(node, classes, NUMBA_API.get(path, ())):
                yield rule, f"{path}:{node.lineno}", finding


def findings(node, classes, numba_api):
    """``(rule, description)`` of each rule that ``node`` breaks (``numba_api``:
    names of the functions of numba's API in its file)."""
    if isinstance(node, ast.ClassDef):
        return _class_findings(node, classes)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _function_findings(node, node.name in numba_api)
    return []


def _class_findings(node, classes):
    length = class_lines(node)
    return [*([("without_interface", node.name)]
              if not realizes_an_interface(node, classes) else []),
            *([("long_classes", f"{node.name} ({length} lines)")]
              if length > MAX_CLASS_LINES else [])]


def _function_findings(node, numba_signature):
    length, count = body_lines(node), len(parameters(node))
    delegates = numba_signature and length <= 1
    return [*([("long_functions", f"{node.name} ({length} lines)")]
              if length > MAX_FUNCTION_LINES else []),
            *([("many_parameters", f"{node.name} ({count} parameters)")]
              if count > MAX_PARAMETERS and not delegates else [])]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*", default=[str(ROOT / "unigpu")])
    parser.add_argument("--strict", action="store_true",
                        help="exit code 1 if a rule is broken")
    parser.add_argument("--docstrings-only", action="store_true",
                        help="only the rules of the docstrings")
    options = parser.parse_args(argv)
    report = check(options.paths, DOCSTRING_RULES if options.docstrings_only else RULES)
    print(json.dumps(report, indent=1))
    print(summary(report), file=sys.stderr)
    return 1 if options.strict and any(report.values()) else 0


def summary(report):
    """``"81 without_interface, 9 long_classes..."``, or ``"clean"``."""
    return ", ".join(f"{len(found)} {rule}" for rule, found in report.items() if found) \
        or "clean"


if __name__ == "__main__":
    sys.exit(main())
