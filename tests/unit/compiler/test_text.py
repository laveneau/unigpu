"""Formatting of the C text (unit: no collaborator)."""

import pytest

from unigpu.compiler.text import is_identifier, parenthesize, strip_parens


@pytest.mark.parametrize("code, expected", [
    ("((a + b))", "a + b"), ("(a) + (b)", "(a) + (b)"), ("a", "a"), ("((a) * (b))", "(a) * (b)"),
])
def test_strip_parens(code, expected):
    assert strip_parens(code) == expected


@pytest.mark.parametrize("code, expected", [
    ("x", "x"), ("_ug_tid.x", "_ug_tid.x"), ("16", "16"), ("(a + b)", "(a + b)"),
    ("a + b", "(a + b)"),
])
def test_parenthesize_encloses_the_compound_operands(code, expected):
    assert parenthesize(code) == expected


def test_identifiers():
    assert is_identifier("abc") and not is_identifier("a.b")
