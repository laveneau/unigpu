"""ProgramBuilder alone (unit: collaborators mocked)."""

import inspect

from unigpu.compiler.program import Program, ProgramBuilder


def test_the_builder_realizes_the_services_of_the_program():
    assert issubclass(ProgramBuilder, Program)
    assert Program.__abstractmethods__ == {"add_helper", "constant_array", "specialize"}


def test_a_specialization_is_asked_for_a_function_and_its_arguments_only():
    """The caller locates the errors: the program knows neither its nodes nor its context."""
    assert list(inspect.signature(Program.specialize).parameters) == ["self", "function",
                                                                       "arguments"]
