"""Formatting of the C text (parentheses, identifiers)."""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_SIMPLE_OPERAND = re.compile(r"[A-Za-z_][\w.]*|\d+")


def strip_parens(code: str) -> str:
    """Remove superfluous enclosing parentheses: ``((a + b))`` → ``a + b``.

    :param code: C expression.
    :return: the same expression; ``(a) + (b)`` stays as it is.
    """
    while code.startswith("(") and code.endswith(")") and _encloses(code):
        code = code[1:-1]
    return code


def _encloses(code: str) -> bool:
    """Tell whether the first parenthesis is closed by the last one.

    :param code: text that starts and ends with a parenthesis.
    :return: false for ``(a) + (b)``.
    """
    depth = 0
    for position, char in enumerate(code):
        depth += (char == "(") - (char == ")")
        if depth == 0 and position < len(code) - 1:
            return False
    return True


def parenthesize(code: str) -> str:
    """Parenthesize an operand, unless it is simple.

    :param code: C expression.
    :return: the expression as it is if it is a name (``a``, ``a.x``) or an integer literal, and
        between parentheses otherwise.
    """
    return code if _SIMPLE_OPERAND.fullmatch(code) else f"({strip_parens(code)})"


def is_identifier(code: str) -> bool:
    """Recognize a plain C identifier.

    :param code: C expression.
    :return: false for ``a.x`` and for a literal.
    """
    return _IDENTIFIER.fullmatch(code) is not None
