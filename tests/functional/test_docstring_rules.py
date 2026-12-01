"""The rules of the docstrings (tests/tools/docstring_rules.py)."""

import ast
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import docstring_rules as rules


def check(source):
    """``{rule: [descriptions]}`` of the rules that ``source`` breaks."""
    report = {}
    for rule, _, description in rules.findings({"module.py": ast.parse(textwrap.dedent(source))}):
        report.setdefault(rule, []).append(description)
    return report


def test_modules_classes_and_functions_need_a_docstring():
    assert check('''
        class Public:
            def __init__(self): ...

            def _method(self):
                def nested(): ...

        async def function(): ...
    ''') == {"undocumented": ["module", "Public", "Public.__init__", "Public._method",
                              "nested", "function"]}


def test_an_empty_module_needs_no_docstring():
    assert check("") == {}


def test_a_finding_gives_its_path_and_its_line():
    tree = ast.parse('"""Module."""\n\ndef function(): ...\n')
    assert list(rules.findings({"module.py": tree})) == [
        ("undocumented", "module.py:3", "function")]


def test_the_parameters_need_a_description():
    assert check('''
        """Module."""
        def function(a, /, b, *args, c, **options):
            """Function.

            :param a: first.
            :param c:
            :param **options: others.
            """
    ''') == {"undescribed": ["function (b, args, c)"]}


def test_self_and_cls_need_no_description():
    assert check('''
        """Module."""
        class A:
            """Class."""
            def method(self):
                """Method."""
            @classmethod
            def build(cls):
                """Method."""
    ''') == {}


@pytest.mark.parametrize("signature, body, described", [
    ("() -> int", "...", False),
    ("() -> Optional[int]", "...", False),
    ("()", "return 1", False),
    ("()", "yield 1", False),
    ("()", "yield from items", False),
    ("() -> None", "return None", True),
    ("() -> 'None'", "...", True),
    ("() -> typing.NoReturn", "...", True),
    ("()", "return", True),
    ("()", "return None", True),
])
def test_the_values_need_a_description(signature, body, described):
    report = check(f'"""Module."""\ndef function{signature}:\n    """Function."""\n    {body}')
    assert report == ({} if described else {"undescribed": ["function (return)"]})


def test_a_described_value_is_accepted():
    assert check('''
        """Module."""
        def function() -> int:
            """Function.

            :return: a value.
            """
    ''') == {}


def test_the_values_of_the_nested_functions_are_their_own():
    assert check('''
        """Module."""
        def function():
            """Function."""
            def nested():
                """Nested."""
                return 1
            run(lambda: (yield))
    ''') == {"undescribed": ["nested (return)"]}


@pytest.mark.parametrize("decorator", ["property", "functools.cached_property",
                                       "abc.abstractproperty"])
def test_the_docstring_of_a_property_describes_its_value(decorator):
    assert check(f'''
        """Module."""
        class A:
            """Class."""
            @{decorator}
            def size(self) -> int:
                """Size in bytes."""
    ''') == {}


@pytest.mark.parametrize("constructor", ["__init__(self, a, b)", "__new__(cls, a, b) -> A"])
def test_the_class_describes_the_parameters_of_its_constructor(constructor):
    assert check(f'''
        """Module."""
        class A:
            """Class.

            :param a: first.
            """
            def {constructor}:
                """Constructor."""
    ''') == {"undescribed": [f"A.{constructor.split('(')[0]} (b)"]}


def test_the_parent_class_does_not_describe_the_constructor():
    assert check('''
        """Module."""
        class A:
            """Class.

            :param a: first.
            """
            def __init__(self, a):
                """Constructor."""

        class B(A):
            """Class."""
            def __init__(self, a):
                """Constructor."""
    ''') == {"undescribed": ["B.__init__ (a)"]}


def test_the_interface_describes_the_parameters_and_the_value():
    assert check('''
        """Module."""
        class Interface(Generic[T]):
            """Class."""
            def run(self, a, b) -> int:
                """Method.

                :param a: first.
                :param b: second.
                :return: a value.
                """

        class Base(module.Interface[int]):
            """Class."""

        class Realization(Base):
            """Class."""
            def run(self, a, b, c) -> int:
                """Method."""

            def other(self, a):
                """Method."""
    ''') == {"undescribed": ["Realization.run (c)", "Realization.other (a)"]}


def test_a_class_of_the_same_file_comes_first():
    def module(name, field):
        return ast.parse(textwrap.dedent(f'''
            """Module."""
            class Base:
                """Class."""
                def run(self, a):
                    """Method.

                    {field}
                    """

            class {name}(Base):
                """Class."""
                def run(self, a):
                    """Method."""
        '''))

    trees = {"a.py": module("A", ":param a: first."), "b.py": module("B", "Text.")}
    assert [(path.split(":")[0], description)
            for _, path, description in rules.findings(trees)] == [
        ("b.py", "Base.run (a)"), ("b.py", "B.run (a)")]


def test_a_class_that_derives_from_itself_is_accepted():
    assert check('''
        """Module."""
        class A(library.A):
            """Class."""
            def run(self, a):
                """Method."""
    ''') == {"undescribed": ["A.run (a)"]}


def test_the_described_parameters_must_exist():
    assert check('''
        """Module."""
        def function(a):
            """Function.

            :param a: first.
            :param removed: second.
            """

        class A:
            """Class.

            :param a: first.
            :param removed: second.
            """
            def __init__(self, a):
                """Constructor."""

            def run(self):
                """Method.

                :param removed: first.
                """
    ''') == {"unknown_parameters": ["function (removed)", "A (removed)", "A.run (removed)"]}


def test_a_class_can_describe_its_fields_and_the_inherited_constructor():
    assert check('''
        """Module."""
        class Fields(NamedTuple):
            """Class.

            :param a: first.
            """
            a: int

        class Base:
            """Class.

            :param b: first.
            """
            def __init__(self, b):
                """Constructor."""

        class Derived(Base):
            """Class.

            :param b: first.
            """
    ''') == {}
