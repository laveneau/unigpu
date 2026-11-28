"""ParsedSource alone: reading the source of a function (unit)."""

import ast

import pytest

from unigpu.compiler.source import FunctionSource, ParsedSource
from unigpu.errors import TranslationError


def test_the_parsed_source_realizes_the_source_of_a_function():
    assert issubclass(ParsedSource, FunctionSource)


def test_only_plain_python_functions_defined_in_a_file_are_read():
    with pytest.raises(TranslationError, match="not found"):
        ParsedSource(len)
    lambda_kernel = lambda a: a
    with pytest.raises(TranslationError, match="plain Python function"):
        ParsedSource(lambda_kernel)

    def with_defaults(a, b=1):
        pass

    with pytest.raises(TranslationError, match="positional"):
        ParsedSource(with_defaults)


def test_the_environment_holds_the_globals_the_closure_and_the_builtins():
    captured = 42

    def closure(a):
        a[0] = captured

    source = ParsedSource(closure)
    assert source.lookup("captured") == 42 and source.lookup("len") is len
    assert FunctionSource.is_missing(source.lookup("nothing_here"))
    assert source.param_names == ("a",) and source.locate(None) is None


def decorated(a):
    a[0] = 1


def test_a_rewritten_tree_is_rebuilt_at_the_lines_of_the_source():
    source = ParsedSource(decorated)
    tree = source.tree
    tree.body[0].value = ast.Constant(2)
    tree.decorator_list = [ast.Name("ignored", ast.Load())]
    rebuilt = source.rebuild(tree, {})
    values = [0]
    rebuilt(values)
    assert values == [2] and source.body is tree.body
    assert rebuilt.__code__.co_firstlineno == source.firstline
    assert rebuilt.__code__.co_filename == source.filename
