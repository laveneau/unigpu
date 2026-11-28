"""Translation errors and their location (unit: no collaborator)."""

from unigpu.errors import CompilationError, SourcePosition, TranslationError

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


def test_a_compilation_error_shows_the_generated_code_with_its_line_numbers():
    error = CompilationError("rejected", "int a;\nint b;")
    assert str(error) == "rejected\n\n--- generated code ---\n   1 | int a;\n   2 | int b;"
    assert error.source == "int a;\nint b;"


def test_a_compilation_error_without_code_is_its_message():
    assert str(CompilationError("rejected")) == "rejected"
