"""Writing indented C code (unit: no collaborator)."""

from unigpu.compiler.writer import CodeWriter, IndentedWriter

from ..mocks import realizes


def test_the_writer_realizes_the_code_writer():
    assert realizes(IndentedWriter, CodeWriter)


def test_the_blocks_indent_their_lines():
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


def test_the_body_of_a_function_is_indented_once():
    writer = IndentedWriter()
    writer.line("x;")
    assert writer.lines == ["    x;"]
    writer.lines.append("not written")
    assert writer.lines == ["    x;"]
