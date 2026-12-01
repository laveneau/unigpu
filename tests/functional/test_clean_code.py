"""The checker of the rules of clean code (tests/tools/check_clean_code.py)."""

import json
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_clean_code as checker

#: Module that follows every rule.
DOCUMENTED = '''"""Module."""
def small(a):
    """Function.

    :param a: any value.
    :return: the same one.
    """
    return a
'''


def report_of(tmp_path, source):
    path = tmp_path / "module.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return checker.check([str(path)])


def names(entries):
    return [entry.split(" ", 1)[1] for entry in entries]


def test_interfaces_and_their_realizations_are_accepted(tmp_path):
    report = report_of(tmp_path, """
        from abc import ABC, abstractmethod
        from typing import Protocol

        class Interface(ABC):
            @abstractmethod
            def run(self): ...

        class Realization(Interface):
            def run(self): ...

        class Derived(Realization): ...

        class Callable_(Protocol):
            def __call__(self): ...

        class Alone: ...

        class Data(dict): ...
    """)
    assert names(report["without_interface"]) == ["Alone", "Data"]


def test_long_classes_are_reported(tmp_path):
    body = "\n".join(f"    a{i} = {i}" for i in range(checker.MAX_CLASS_LINES))
    report = report_of(tmp_path, f"class Long:\n{body}\n\nclass Short:\n    a = 1\n")
    assert names(report["long_classes"]) == [f"Long ({checker.MAX_CLASS_LINES + 1} lines)"]


def test_classes_are_measured_without_any_of_their_docstrings(tmp_path):
    body = "\n".join(f"    a{i} = {i}" for i in range(checker.MAX_CLASS_LINES - 3))
    report = report_of(tmp_path, f'''
class Fits:
    """A docstring
    on two lines."""
    def method(self):
        """A docstring

        :return: on three lines.
        """
        return 0
{body}

class TooLong:
    """A docstring."""
    def method(self):
        """A docstring."""
        return 0
    "Not a docstring."
{body}
''')
    assert names(report["long_classes"]) == [
        f"TooLong ({checker.MAX_CLASS_LINES + 1} lines)"]


def test_the_body_of_functions_is_measured_without_the_docstring(tmp_path):
    lines = "\n".join(f"    a{i} = {i}" for i in range(checker.MAX_FUNCTION_LINES))
    report = report_of(tmp_path, f'''
def fits():
    """A docstring
    on two lines."""
{lines}

def too_long():
{lines}
    return 0

def empty():
    """Only a docstring."""
''')
    assert names(report["long_functions"]) == [
        f"too_long ({checker.MAX_FUNCTION_LINES + 1} lines)"]


def test_the_docstrings_of_the_nested_functions_are_not_measured_either(tmp_path):
    lines = "\n".join(f"    a{i} = {i}" for i in range(checker.MAX_FUNCTION_LINES - 2))
    report = report_of(tmp_path, f'''
def fits():
    """A docstring."""
    def nested():
        """A docstring
        on two lines."""
        return 0
{lines}
''')
    assert report["long_functions"] == []


def test_parameters_are_counted_without_self_and_cls(tmp_path):
    report = report_of(tmp_path, """
        class A:
            def method(self, a, b, c): ...

            @classmethod
            def build(cls, a, b, c): ...

        def function(a, b, *, c, d): ...

        def positional(a, b, /, c, d): ...
    """)
    assert names(report["many_parameters"]) == [
        "function (4 parameters)", "positional (4 parameters)"]


@pytest.mark.parametrize("strict, expected", [(False, 0), (True, 1)])
def test_strict_mode_fails_when_a_rule_is_broken(tmp_path, capsys, strict, expected):
    path = tmp_path / "module.py"
    path.write_text('"""Module."""\nclass Alone:\n    """Class."""\n', encoding="utf-8")
    assert checker.main([str(path), *(["--strict"] if strict else [])]) == expected
    assert capsys.readouterr().err.strip() == "1 without_interface"


def test_clean_code_passes_in_strict_mode(tmp_path, capsys):
    path = tmp_path / "module.py"
    path.write_text(DOCUMENTED, encoding="utf-8")
    assert checker.main([str(path), "--strict"]) == 0
    assert capsys.readouterr().err.strip() == "clean"


def test_the_rules_of_the_docstrings_are_checked_too(tmp_path):
    report = report_of(tmp_path, '''
        """Module."""
        def undocumented(): ...

        def undescribed(a):
            """Function.

            :param b: unknown.
            """
    ''')
    assert {rule: names(found) for rule, found in report.items() if found} == {
        "undocumented": ["undocumented"], "undescribed": ["undescribed (a)"],
        "unknown_parameters": ["undescribed (b)"]}
    assert report["undocumented"][0].endswith("module.py:3 undocumented")


def test_the_rules_of_the_docstrings_can_be_checked_alone(tmp_path, capsys):
    path = tmp_path / "module.py"
    path.write_text('"""Module."""\nclass Alone: ...\n', encoding="utf-8")
    assert checker.main([str(path), "--strict", "--docstrings-only"]) == 1
    output = capsys.readouterr()
    assert output.err.strip() == "1 undocumented"
    assert tuple(json.loads(output.out)) == ("undocumented", "undescribed", "unknown_parameters")


def test_the_examples_follow_the_rules_of_the_docstrings():
    report = checker.check([checker.ROOT / "examples"], checker.DOCSTRING_RULES)
    assert not any(report.values()), report


def test_errors_and_enumerations_follow_the_language(tmp_path):
    report = report_of(tmp_path, """
        import enum

        class ProjectError(Exception): ...

        class Derived(ProjectError): ...

        class Both(ProjectError, MemoryError): ...

        class Advice(UserWarning): ...

        class Colour(enum.Enum):
            RED = 1

        class Flags(enum.Flag):
            A = 1

        class Alone: ...
    """)
    assert names(report["without_interface"]) == ["Alone"]


def test_the_numba_api_keeps_its_parameters_if_it_delegates(tmp_path, monkeypatch):
    path = tmp_path / "api.py"
    path.write_text(textwrap.dedent("""
        def to_device(obj, stream=0, copy=True, to=None):
            return delegate(obj, stream, copy, to)

        def device_array(shape, dtype, strides, order, stream):
            checked = check(shape)
            return delegate(checked, dtype, strides, order, stream)

        def other(a, b, c, d):
            return a
    """), encoding="utf-8")
    monkeypatch.setattr(checker, "NUMBA_API", {str(path): {"to_device", "device_array"}})
    report = checker.check([str(path)])
    assert names(report["many_parameters"]) == [
        "device_array (5 parameters)", "other (4 parameters)"]


def test_the_abstract_classes_of_the_standard_library_are_interfaces(tmp_path):
    report = report_of(tmp_path, """
        import contextlib
        import numbers
        from collections.abc import Mapping
        from typing import Sequence

        class Scope(contextlib.AbstractContextManager): ...

        class Items(Sequence): ...

        class Table(Mapping): ...

        class Position(numbers.Integral): ...

        class Alone(object): ...
    """)
    assert names(report["without_interface"]) == ["Alone"]
