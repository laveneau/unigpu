"""Check the rules of clean code of docs/architecture.md on the sources of unigpu.

Reports, as JSON on standard output::

    {"without_interface": [...], "long_classes": [...], "long_functions": [...],
     "many_parameters": [...]}

each entry being ``"path:line name (measure)"``:

* the classes that realize no interface: neither an interface themselves (an
  abstract class, a ``Protocol``) nor derived from one of the project;
* the classes longer than ``MAX_CLASS_LINES`` lines;
* the functions whose body (docstring excluded) is longer than
  ``MAX_FUNCTION_LINES`` lines;
* the functions with more than ``MAX_PARAMETERS`` parameters (``self`` and
  ``cls`` excluded).

    python tests/tools/check_clean_code.py [--strict] [paths...]

``--strict`` (CI): exit code 1 if a rule is broken.
"""

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MAX_CLASS_LINES = 100
MAX_FUNCTION_LINES = 10
MAX_PARAMETERS = 3

_INTERFACE_BASES = {"ABC", "Protocol"}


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


def realizes_an_interface(node, classes, seen=frozenset()):
    """Is ``node`` an interface, or derived from an interface of the project?"""
    if is_interface(node):
        return True
    bases = [classes[name][1] for name in _base_names(node)
             if name in classes and name not in seen]
    return any(realizes_an_interface(base, classes, seen | {node.name}) for base in bases)


def body_lines(node):
    """Lines of the body of a function, its docstring excluded."""
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    return body[-1].end_lineno - body[0].lineno + 1 if body else 0


def parameters(node):
    """Named parameters of a function, ``self`` and ``cls`` excluded."""
    arguments = node.args
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]]
    return [name for name in names if name not in ("self", "cls")]


RULES = ("without_interface", "long_classes", "long_functions", "many_parameters")


def check(paths):
    """Report of the rules broken in ``paths``."""
    trees = parse(paths)
    classes = classes_of(trees)
    report = {rule: [] for rule in RULES}
    for path, tree in trees.items():
        for node in ast.walk(tree):
            for rule, finding in findings(node, classes):
                report[rule].append(f"{path}:{node.lineno} {finding}")
    return report


def findings(node, classes):
    """``(rule, description)`` of each rule that ``node`` breaks."""
    if isinstance(node, ast.ClassDef):
        return _class_findings(node, classes)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _function_findings(node)
    return []


def _class_findings(node, classes):
    length = node.end_lineno - node.lineno + 1
    return [*([("without_interface", node.name)]
              if not realizes_an_interface(node, classes) else []),
            *([("long_classes", f"{node.name} ({length} lines)")]
              if length > MAX_CLASS_LINES else [])]


def _function_findings(node):
    length, count = body_lines(node), len(parameters(node))
    return [*([("long_functions", f"{node.name} ({length} lines)")]
              if length > MAX_FUNCTION_LINES else []),
            *([("many_parameters", f"{node.name} ({count} parameters)")]
              if count > MAX_PARAMETERS else [])]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*", default=[str(ROOT / "unigpu")])
    parser.add_argument("--strict", action="store_true",
                        help="exit code 1 if a rule is broken")
    options = parser.parse_args(argv)
    report = check(options.paths)
    print(json.dumps(report, indent=1))
    print(summary(report), file=sys.stderr)
    return 1 if options.strict and any(report.values()) else 0


def summary(report):
    """``"81 without_interface, 9 long_classes..."``, or ``"clean"``."""
    return ", ".join(f"{len(found)} {rule}" for rule, found in report.items() if found) \
        or "clean"


if __name__ == "__main__":
    sys.exit(main())
