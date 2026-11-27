"""Formatting of the C text (parentheses, identifiers)."""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_SIMPLE_OPERAND = re.compile(r"[A-Za-z_][\w.]*|\d+")


def strip_parens(code: str) -> str:
    """Remove superfluous enclosing parentheses: ``((a + b))`` → ``a + b``."""
    while code.startswith("(") and code.endswith(")") and _encloses(code):
        code = code[1:-1]
    return code


def _encloses(code: str) -> bool:
    depth = 0
    for position, char in enumerate(code):
        depth += (char == "(") - (char == ")")
        if depth == 0 and position < len(code) - 1:
            return False
    return True


def parenthesize(code: str) -> str:
    """Parenthesize ``code`` unless it is an identifier or an integer literal."""
    return code if _SIMPLE_OPERAND.fullmatch(code) else f"({strip_parens(code)})"


def is_identifier(code: str) -> bool:
    """True if ``code`` is a plain C identifier."""
    return _IDENTIFIER.fullmatch(code) is not None
