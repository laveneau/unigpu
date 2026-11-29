"""Rewriting of the loops of a kernel, to follow its progress.

The state of a stopped thread is that of its variables, the only part of a
generator that Python shows (see ``cooperative_thread.py``). The rewriting:

* makes each ``while`` loop stop from time to time: a ``for`` loop, much faster
  than a counter, makes its turns in groups. The simulator gives each group but
  the first one (see ``pace.py``). Where the thread is in its group changes the
  next stop, not what the thread computes: it is not a part of the state;
* keeps in variables what the ``for`` loops hide: their range and their turn;
* refuses the kernels where Python would hide something else: two different
  states could then look the same, and the simulator would report a deadlock
  that does not exist. These kernels run without this detection.
"""

from __future__ import annotations

import ast
import itertools
from typing import Any, List, Tuple, Union

from ...compiler.source import FunctionSource, TreeRewriter
from .barrier_requests import LOOP
from .cooperative import REQUEST_FUNCTION, CooperativeUnavailableError
from .pace import PACE_PREFIX

#: Number of turns of a ``while`` loop before its first stop: a short loop never stops.
FIRST_STOP = 100

#: First turns: a constant, because a kernel may use the name ``range``.
_FIRST_TURNS = tuple(range(FIRST_STOP))

#: A ``while`` loop that stops: its condition replaces ``condition``, and its body follows
#: the ``if``. Its ``break`` leaves both loops, its ``continue`` starts the next turn.
_STOPPING_LOOP = """
{pace}{number} = {turns}
while True:
    for {pace}turn in {pace}{number}:
        if not condition:
            break
    else:
        {pace}{number} = yield {request}
        continue
    break
"""

_HIDING_NAMES = ("Lambda", "FunctionDef", "AsyncFunctionDef", "ClassDef", "ListComp", "SetComp",
                 "DictComp", "GeneratorExp", "NamedExpr", "With", "Try", "TryStar", "Match",
                 "Global", "Nonlocal")

#: Constructs that hide a part of the state, or change a variable within an expression
#: (some only exist in recent versions of Python).
_HIDING: Tuple[type, ...] = tuple(getattr(ast, name) for name in _HIDING_NAMES
                                  if hasattr(ast, name))

_STOPS = (ast.Yield, ast.YieldFrom)


class KeptLoops(TreeRewriter):
    """Keep the loops as they are: their progress is not followed."""

    def __init__(self, source: FunctionSource):
        """Nothing to know about ``source``."""

    def visit(self, node: ast.AST) -> ast.AST:
        return node


class LoopRewriter(ast.NodeTransformer, TreeRewriter):
    """Make the ``while`` loops stop from time to time, and the ``for`` loops show their turn.

    :param source: source of the rewritten function.
    """

    def __init__(self, source: FunctionSource):
        self._source = source
        self._numbers = itertools.count()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """:raises CooperativeUnavailableError: if the variables of the function do not show
            its whole state."""
        if node.name != self._source.name or hasattr(self._source.py_func, "__wrapped__"):
            raise CooperativeUnavailableError("source of another function")
        _refuse_if(any(isinstance(child, _HIDING) for child in ast.walk(node)
                       if child is not node))
        self.generic_visit(node)
        _refuse_if(any(map(_hides_a_value, ast.walk(node))))
        return node

    def visit_While(self, node: ast.While) -> List[ast.stmt]:
        """:raises CooperativeUnavailableError: if the loop has an ``else`` (as on GPUs): its
            ``break`` would not leave the same loop."""
        _refuse_if(bool(node.orelse))
        number = next(self._numbers)
        self.generic_visit(node)
        line = self._source.firstline + node.lineno - 1
        return _stopping_loop(node, number, f"{REQUEST_FUNCTION}({LOOP!r}, None, {line})")

    def visit_For(self, node: ast.For) -> Union[ast.stmt, List[ast.stmt]]:
        self.generic_visit(node)
        if not _stops(node):
            return node
        number = next(self._numbers)
        items = ast.Assign([ast.Name(f"_ug_items_{number}", ast.Store())], node.iter)
        node.iter = ast.Name(f"_ug_items_{number}", ast.Load())
        node.body[:0] = _statements(f"_ug_turn_{number} += 1", node)
        return [ast.copy_location(items, node), *_statements(f"_ug_turn_{number} = 0", node), node]


def _refuse_if(hidden: bool) -> None:
    """:raises CooperativeUnavailableError: if a part of the state is ``hidden``."""
    if hidden:
        raise CooperativeUnavailableError("the progress of its loops cannot be followed")


def _stopping_loop(node: ast.While, number: int, request: str) -> List[ast.stmt]:
    """Loop ``node``, which gives ``request`` each time it stops."""
    text = _STOPPING_LOOP.format(pace=PACE_PREFIX, number=number, turns=_FIRST_TURNS,
                                 request=request)
    statements: List[Any] = _statements(text, node)
    turns = statements[-1].body[0]
    turns.body[0].test.operand = node.test
    turns.body += node.body
    return statements


def _statements(text: str, loop: ast.stmt) -> List[ast.stmt]:
    """Statements of ``text``, at the line of ``loop``."""
    module = ast.parse(text)
    for node in ast.walk(module):
        ast.copy_location(node, loop)
    return module.body


def _stops(node: ast.AST) -> bool:
    return any(isinstance(child, _STOPS) for child in ast.walk(node))


def _hides_a_value(node: ast.AST) -> bool:
    """Does Python keep a value out of the variables while ``node``, an expression or an
    assignment, stops? A value made of variables and constants hides nothing."""
    if not isinstance(node, (ast.expr, ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return False
    operands = list(ast.iter_child_nodes(node))
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        operands.reverse()  # the value is computed before the targets
    last_stop = max((i for i, operand in enumerate(operands) if _stops(operand)), default=0)
    return any(_may_change(operand) for operand in operands[:last_stop])


def _may_change(node: ast.AST) -> bool:
    """May the value of ``node`` change while the variables do not?"""
    return any(isinstance(child, (ast.Call, ast.Subscript, *_STOPS)) for child in ast.walk(node))
