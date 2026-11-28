"""C names: reserved words and unique names (unit: no collaborator)."""

from unigpu.compiler.naming import NameCounter, UniqueNames, c_identifier

from ..mocks import realizes


def test_c_identifier_renames_reserved_words():
    assert c_identifier("total") == "total"
    assert c_identifier("int") == "int_" and c_identifier("clamp") == "clamp_"
    assert c_identifier("_ug_x") == "_ug_x_"


def test_the_counter_realizes_the_unique_names():
    assert realizes(NameCounter, UniqueNames)


def test_a_taken_name_gets_a_numeric_suffix():
    names = NameCounter()
    names.reserve("a")
    assert names.unique("a") == "a_2" and names.unique("a") == "a_3"
    assert names.unique("b") == "b"
