"""Rules of the docstrings of docs/architecture.md, reported by check_clean_code.py.

* ``undocumented``: every module, class, method and function has a docstring,
  the private, special and nested ones included;
* ``undescribed``: ``:param name:`` describes each parameter (``self`` and
  ``cls`` excluded) and ``:return:`` the value, if there is one. A method can
  leave it to the method that it overrides, a constructor leaves its
  parameters to its class, and the docstring of a property is the description
  of its value;
* ``unknown_parameters``: each described parameter exists.

The quality of the texts is for the reader to judge.
"""

import ast
import re
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

RULES = ("undocumented", "undescribed", "unknown_parameters")

_PARAMETER = re.compile(r"^:param \*{0,2}(\w+): *\S", re.MULTILINE)
_RETURN = re.compile(r"^:return: *\S", re.MULTILINE)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_CONSTRUCTORS = ("__init__", "__new__")
_PROPERTIES = ("property", "cached_property", "abstractproperty")
_NO_VALUE = ("None", "NoReturn")

#: ``(rule, "path:line", description)``.
Finding = Tuple[str, str, str]
Trees = Dict[str, ast.Module]


class Definition(NamedTuple):
    """A module, a class or a function, and where it is defined."""

    node: ast.AST
    path: str
    #: Class of the method, ``None`` for anything else.
    owner: "Optional[Definition]" = None

    @property
    def name(self) -> str:
        """``"function"``, ``"Class"`` or ``"Class.method"`` (``"module"`` for a module)."""
        name = getattr(self.node, "name", "module")
        return f"{self.owner.name}.{name}" if self.owner else name

    @property
    def location(self) -> str:
        """``"path:line"``."""
        return f"{self.path}:{getattr(self.node, 'lineno', 1)}"

    @property
    def docstring(self) -> str:
        """Docstring of the definition (empty if it has none)."""
        return ast.get_docstring(self.node) or ""


class Classes:
    """Classes of the project, found by their name: those of the same file first.

    :param definitions: definitions of the whole project.
    """

    def __init__(self, definitions: List[Definition]):
        """Index the classes by their name, and by their file and their name."""
        classes = [d for d in definitions if isinstance(d.node, ast.ClassDef)]
        self._by_name = {d.node.name: d for d in classes}
        self._by_file = {(d.path, d.node.name): d for d in classes}

    def ancestors(self, cls: Definition, seen: Tuple[Definition, ...] = ()) -> Iterator[Definition]:
        """List the classes of the project from which a class derives.

        :param cls: the class.
        :param seen: classes already found, which are skipped.
        :return: its base classes, each one followed by its own.
        """
        for base in self._bases(cls):
            if base not in (cls, *seen):
                yield base
                yield from self.ancestors(base, (cls, *seen))

    def _bases(self, cls: Definition) -> List[Definition]:
        """List the direct base classes that belong to the project.

        :param cls: the class.
        :return: definitions of these classes.
        """
        names = [ast.unparse(base).split("[")[0].split(".")[-1] for base in cls.node.bases]
        found = [self._by_file.get((cls.path, name), self._by_name.get(name)) for name in names]
        return [base for base in found if base is not None]


def definitions_of(node: ast.AST, parent: Definition) -> Iterator[Definition]:
    """List the classes and the functions that a node contains, at any depth.

    :param node: the node, searched from its children.
    :param parent: innermost definition around them.
    :return: their definitions, in the order of the source.
    """
    owner = parent if isinstance(parent.node, ast.ClassDef) else None
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, *_FUNCTIONS)):
            definition = Definition(child, parent.path, owner)
            yield definition
            yield from definitions_of(child, definition)
        else:
            yield from definitions_of(child, parent)


def findings(trees: Trees) -> Iterator[Finding]:
    """Find the rules that a project breaks.

    :param trees: syntax tree of each file, by path.
    :return: a finding for each definition and each rule that it breaks.
    """
    definitions: List[Definition] = []
    for path, tree in trees.items():
        module = Definition(tree, path)
        definitions += [module, *definitions_of(tree, module)]
    classes = Classes(definitions)
    for definition in definitions:
        yield from _findings(definition, classes)


def _findings(definition: Definition, classes: Classes) -> Iterator[Finding]:
    """Find the rules that a definition breaks.

    :param definition: the definition.
    :param classes: classes of the project.
    :return: a finding for each rule.
    """
    if not definition.docstring:
        if definition.name != "module" or definition.node.body:
            yield "undocumented", definition.location, definition.name
        return
    for rule, names in (("undescribed", _undescribed(definition, classes)),
                        ("unknown_parameters", _unknown_parameters(definition, classes))):
        if names:
            yield rule, definition.location, f"{definition.name} ({', '.join(names)})"


def _undescribed(definition: Definition, classes: Classes) -> List[str]:
    """Find what the docstrings of a function leave out.

    :param definition: the function (nothing is expected of a module or a class).
    :param classes: classes of the project.
    :return: names of its parameters, then ``"return"`` for its value.
    """
    if not isinstance(definition.node, _FUNCTIONS):
        return []
    docstrings = "\n".join(_docstrings(definition, classes))
    described = _described(docstrings)
    missing = [name for name in _parameters(definition.node) if name not in described]
    returns = _needs_return(definition.node) and not _RETURN.search(docstrings)
    return missing + ["return"] * returns


def _docstrings(function: Definition, classes: Classes) -> Iterator[str]:
    """List the docstrings that can describe the parameters and the value of a function.

    :param function: the function.
    :param classes: classes of the project.
    :return: its own, then that of its class for a constructor, and those of
        the overridden methods for another method.
    """
    yield function.docstring
    if function.owner and function.node.name in _CONSTRUCTORS:
        yield function.owner.docstring
    elif function.owner:
        for ancestor in classes.ancestors(function.owner):
            yield from (ast.get_docstring(method) or "" for method in _methods(ancestor)
                        if method.name == function.node.name)


def _methods(cls: Definition) -> List[ast.FunctionDef]:
    """List the methods that a class defines itself.

    :param cls: the class.
    :return: nodes of the methods.
    """
    return [item for item in cls.node.body if isinstance(item, _FUNCTIONS)]


def _described(docstring: str) -> List[str]:
    """Find the parameters that a docstring describes.

    :param docstring: text without its indentation.
    :return: names of the parameters whose description is not empty.
    """
    return _PARAMETER.findall(docstring)


def _parameters(function: ast.FunctionDef) -> List[str]:
    """Name the parameters of a function.

    :param function: node of the function.
    :return: names of all its parameters but ``self`` and ``cls``, in order.
    """
    arguments = function.args
    parameters = [*arguments.posonlyargs, *arguments.args, arguments.vararg,
                  *arguments.kwonlyargs, arguments.kwarg]
    return [p.arg for p in parameters if p is not None and p.arg not in ("self", "cls")]


def _needs_return(function: ast.FunctionDef) -> bool:
    """Tell whether a function needs a ``:return:``.

    :param function: node of the function.
    :return: whether it gives a value and is neither a constructor nor a property.
    """
    decorators = [ast.unparse(d).split(".")[-1] for d in function.decorator_list]
    if function.name in _CONSTRUCTORS or any(d in _PROPERTIES for d in decorators):
        return False
    if function.returns is None:
        return any(_gives_a_value(item) for item in _own_nodes(function))
    return ast.unparse(function.returns).strip("'\"").split(".")[-1] not in _NO_VALUE


def _gives_a_value(node: ast.AST) -> bool:
    """Tell whether a node makes its function give a value.

    :param node: any node.
    :return: whether it is a ``yield`` or the ``return`` of something else than ``None``.
    """
    if isinstance(node, ast.Return) and node.value is not None:
        return ast.unparse(node.value) != "None"
    return isinstance(node, (ast.Yield, ast.YieldFrom))


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """List the nodes of a function, without those of its inner functions and classes.

    :param node: node of the function, or one of its nodes.
    :return: the nodes below it.
    """
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            yield child
            yield from _own_nodes(child)


def _unknown_parameters(definition: Definition, classes: Classes) -> List[str]:
    """Find the parameters that a docstring describes but that do not exist.

    :param definition: the module, the class or the function.
    :param classes: classes of the project.
    :return: names of these parameters.
    """
    known: Set[str] = set()
    if isinstance(definition.node, ast.ClassDef):
        for cls in (definition, *classes.ancestors(definition)):
            known.update(_constructor_parameters(cls))
    elif isinstance(definition.node, _FUNCTIONS):
        known.update(_parameters(definition.node))
    return [name for name in _described(definition.docstring) if name not in known]


def _constructor_parameters(cls: Definition) -> Iterator[str]:
    """Name what a class can receive when it is constructed.

    :param cls: the class.
    :return: the parameters of its own constructors, then its annotated fields.
    """
    for method in _methods(cls):
        if method.name in _CONSTRUCTORS:
            yield from _parameters(method)
    yield from (item.target.id for item in cls.node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name))
