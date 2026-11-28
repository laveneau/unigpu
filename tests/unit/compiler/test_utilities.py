"""Small modules of the compiler: names, code writing, conversions, symbol table."""

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.coerce import coerce, python_value
from unigpu.compiler.text import is_identifier, parenthesize, strip_parens
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.naming import NameCounter, UniqueNames, c_identifier
from unigpu.compiler.scope import Scope, SymbolTable, TypedVariable, Variable
from unigpu.compiler.values import CExpression, PointerArray
from unigpu.compiler.writer import CodeWriter, IndentedWriter
from unigpu.errors import TranslationError

from ..mocks import realizes


def test_c_identifier_renames_reserved_words():
    assert c_identifier("total") == "total"
    assert c_identifier("int") == "int_" and c_identifier("clamp") == "clamp_"
    assert c_identifier("_ug_x") == "_ug_x_"


def test_the_counter_and_the_writer_realize_their_interfaces():
    assert realizes(NameCounter, UniqueNames) and realizes(IndentedWriter, CodeWriter)


def test_unique_names():
    names = NameCounter()
    names.reserve("a")
    assert names.unique("a") == "a_2" and names.unique("a") == "a_3"
    assert names.unique("b") == "b"


def test_code_writer_blocks():
    writer = IndentedWriter(level=0)
    writer.open("if (x)")
    writer.line("a;")
    writer.reopen("else")
    writer.line("b;")
    writer.close()
    with writer.block("while (y)"):
        writer.line("c;")
    writer.open()
    writer.close()
    assert writer.lines == ["if (x) {", "    a;", "} else {", "    b;", "}",
                            "while (y) {", "    c;", "}", "{", "}"]


@pytest.mark.parametrize("code, expected", [
    ("((a + b))", "a + b"), ("(a) + (b)", "(a) + (b)"), ("a", "a"), ("((a) * (b))", "(a) * (b)"),
])
def test_strip_parens(code, expected):
    assert strip_parens(code) == expected


def test_parenthesize_and_identifiers():
    assert parenthesize("x") == "x" and parenthesize("_ug_tid.x") == "_ug_tid.x"
    assert parenthesize("16") == "16" and parenthesize("(a + b)") == "(a + b)"
    assert parenthesize("a + b") == "(a + b)"
    assert is_identifier("abc") and not is_identifier("a.b")


def test_coerce_rewrites_constants_and_casts_expressions():
    dialect = OpenCLDialect()
    assert coerce(CExpression("2", T.INT32, const=2), T.FLOAT32, dialect) == "2.0f"
    assert coerce(CExpression("x", T.FLOAT32), T.FLOAT32, dialect) == "x"
    assert coerce(CExpression("x", T.INT32), T.FLOAT32, dialect) == "((float)(x))"
    assert python_value(1, T.BOOL) is True and python_value(2.7, T.INT32) == 2


class TestScope:
    def test_the_symbol_table_realizes_the_scope_of_a_function(self):
        assert realizes(SymbolTable, Scope) and realizes(TypedVariable, Variable)

    def test_assignment_unifies_types(self):
        scope = SymbolTable(T.FLOAT64)
        assert scope.assign("s", T.INT32, True)
        assert scope.assign("s", T.FLOAT32, False)
        assert scope.variable("s").ty is T.FLOAT32
        assert not scope.assign("s", T.INT32, True)

    def test_an_assigned_variable_has_a_type(self):
        scope = SymbolTable(T.FLOAT64)
        scope.assign("s", T.INT32, True)
        assert scope.type_of("s") is T.INT32
        with pytest.raises(KeyError):
            scope.type_of("t")

    def test_parameters_and_annotations_are_fixed(self):
        scope = SymbolTable(T.FLOAT64)
        scope.declare_scalar_parameter("n", T.INT64)
        assert not scope.assign("n", T.FLOAT32, False)
        assert scope.annotate("acc", T.FLOAT32)
        assert not scope.annotate("acc", T.FLOAT32)
        assert not scope.assign("acc", T.FLOAT64, False)
        with pytest.raises(TranslationError, match="already has type"):
            scope.annotate("acc", T.INT32)
        assert [name for name, _ in scope.local_variables()] == ["acc"]

    def test_booleans_stay_booleans(self):
        scope = SymbolTable(T.FLOAT64)
        scope.assign("flag", T.BOOL, False)
        assert not scope.assign("flag", T.BOOL, True)
        assert scope.variable("flag").ty is T.BOOL

    def test_arrays(self):
        scope = SymbolTable(T.FLOAT64)
        array = PointerArray("a", T.ContiguousArrayType(T.FLOAT32, 1), (CExpression("n", T.INT32),))
        scope.declare_array_parameter("a", array)
        scope.start_pass()
        assert scope.array("a") is array
        scope.bind_array("b", array)
        scope.bind_array("b", array)
        other = PointerArray("c", T.ContiguousArrayType(T.INT32, 1),
                             (CExpression("4", T.INT32, const=4),))
        with pytest.raises(TranslationError, match="another array"):
            scope.bind_array("b", other)
        with pytest.raises(TranslationError, match="array"):
            scope.assign("a", T.INT32, False)
        scope.assign("x", T.INT32, False)
        with pytest.raises(TranslationError, match="scalar"):
            scope.bind_array("x", array)
        scope.start_pass()
        assert scope.array("b") is None and scope.array("a") is array
