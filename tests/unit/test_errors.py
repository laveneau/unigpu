"""Translation errors and their location (unit: no collaborator)."""

from unigpu.errors import SourcePosition, TranslationError

HERE = SourcePosition("k.py", 3, "k")


def test_an_error_without_location_receives_one():
    located = TranslationError("wrong").with_location(HERE)
    assert located.location is HERE and str(located) == "[k.py:3, in k()] wrong"


def test_an_error_keeps_its_first_location():
    error = TranslationError("wrong", SourcePosition("k.py", 2, "k"))
    assert error.with_location(HERE) is error


def test_an_unknown_location_leaves_the_error_unlocated():
    error = TranslationError("wrong")
    assert error.with_location(None) is error
