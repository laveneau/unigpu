"""Assignments (unit: the context, the statements, the targets, the operators, the symbols of
the operators and the values are mocked)."""

import ast

import pytest

from unigpu.compiler import assignments
from unigpu.compiler.assignments import AssignmentVisitor
from unigpu.compiler.operators import Operators
from unigpu.compiler.targets import Targets
from unigpu.compiler.translators import StatementVisitor
from unigpu.compiler.values import CExpression
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched
from .statement_doubles import context, statement, statements
from .value_doubles import FLOAT32, INT32, INT64, built, expression

INT = expression("i", INT32)
FLOAT = expression("f", FLOAT32)
SYMBOLS = {ast.Add: "+", ast.Mult: "*", ast.FloorDiv: "//", ast.Div: "/"}


@pytest.fixture(autouse=True)
def symbols(monkeypatch):
    return patched(monkeypatch, assignments, "binary_operator",
                   side_effect=lambda node, ctx: SYMBOLS[type(node.op)])


@pytest.fixture
def built_expression(monkeypatch):
    return built(monkeypatch, assignments, CExpression)


@pytest.fixture
def log():
    return []


@pytest.fixture
def ctx(log):
    ctx = context(log)
    ctx.scope.annotate.return_value = False
    return ctx


@pytest.fixture
def targets():
    return mock_of(Targets)


@pytest.fixture
def operators():
    return mock_of(Operators)


@pytest.fixture
def translate(ctx, targets, operators, log):
    def translate(text, values=None):
        translator = statements(log, {"i": INT, "f": FLOAT, **(values or {})})
        AssignmentVisitor(ctx, targets, operators).visit(statement(text), translator)
        return translator
    return translate


def test_the_assignments_are_visited():
    assert issubclass(AssignmentVisitor, StatementVisitor)


def test_a_value_is_assigned_to_each_target(translate, targets):
    translate("x = y = i")
    assert [ast.unparse(call.args[0]) for call in targets.assign.call_args_list] == ["x", "y"]
    assert all(call.args[1] == INT and ast.unparse(call.args[2]) == "i"
               for call in targets.assign.call_args_list)


@pytest.mark.parametrize("text, hint", [("x = g()", "x"), ("a[0] = g()", None)])
def test_the_value_knows_the_name_it_is_bound_to(text, hint, ctx):
    hints = []
    translator = statements([])
    translator.expressions.value.side_effect = lambda node: hints.append(
        ctx.state.binding_hint) or INT
    AssignmentVisitor(ctx, mock_of(Targets), mock_of(Operators)).visit(statement(text),
                                                                      translator)
    assert hints == [hint] and ctx.state.binding_hint is None


def test_the_binding_hint_is_forgotten_after_an_error(ctx):
    translator = statements([])
    translator.expressions.value.side_effect = TranslationError("wrong")
    with pytest.raises(TranslationError):
        AssignmentVisitor(ctx, mock_of(Targets), mock_of(Operators)).visit(
            statement("x = g()"), translator)
    assert ctx.state.binding_hint is None


def test_an_annotation_fixes_the_type(translate, ctx, targets):
    translator = translate("x: float32 = i")
    translator.expressions.dtype.assert_called_once()
    ctx.scope.annotate.assert_called_once_with("x", translator.expressions.dtype.return_value)
    ctx.mark_changed.assert_not_called()
    assert ast.unparse(targets.assign.call_args.args[0]) == "x"
    assert targets.assign.call_args.args[1] == INT


def test_an_annotation_without_value_declares_the_variable(translate, ctx, targets):
    ctx.scope.annotate.return_value = True
    translate("x: float32")
    ctx.mark_changed.assert_called_once_with()
    targets.assign.assert_not_called()


def test_only_a_name_is_annotated(translate):
    with pytest.raises(TranslationError, match="type annotation on an unsupported target"):
        translate("a[0]: float32 = 1")


@pytest.mark.parametrize("text, result, compact", [
    ("x += i", INT, True),
    ("x *= 2", INT, True),
    ("x //= i", INT, False),
    ("x /= i", FLOAT, False),
    ("x += f", FLOAT, False),
])
def test_an_augmented_assignment_stays_compact_without_conversion(
        text, result, compact, translate, operators, targets, built_expression):
    operators.binary.return_value = result
    translate(text, {"x": INT, "2": expression("2", INT64, weak=True, const=2)})
    stored = targets.store.call_args.args
    assert ast.unparse(stored[0]) == "x"
    if compact:
        assert stored[2] == operators.binary.call_args.args[0]
        assert stored[1].ty == INT32
    else:
        assert stored[1:] == (result,)


def test_a_compact_assignment_declares_its_variable(translate, ctx, operators,
                                                    built_expression):
    operators.binary.return_value = expression("(x + i)", INT32, weak=True)
    translate("x += i", {"x": INT})
    ctx.assign.assert_called_once_with("x", INT32, True)


def test_a_compact_assignment_to_an_element(translate, ctx, operators, targets,
                                            built_expression):
    operators.binary.return_value = FLOAT
    translate("a[0] += f", {"a[0]": FLOAT})
    ctx.assign.assert_not_called()
    built_expression.assert_called_once_with("f", FLOAT32)
    stored, op = targets.store.call_args.args[1:]
    assert (stored.code, stored.ty, op) == ("f", FLOAT32, "+")


def test_the_target_is_read_before_the_operation(translate, operators):
    operators.binary.return_value = FLOAT
    translator = translate("x += f", {"x": FLOAT})
    read = translator.expressions.scalar.call_args_list[0].args[0]
    assert isinstance(read, ast.Name) and isinstance(read.ctx, ast.Load) and read.lineno == 1
    operators.binary.assert_called_once_with("+", FLOAT, FLOAT)


def test_the_operator_is_checked_before_the_operands(symbols, ctx, targets, operators, log):
    symbols.side_effect = TranslationError("unsupported operator")
    node, translator = statement("x @= f"), statements(log)
    with pytest.raises(TranslationError, match="unsupported operator"):
        AssignmentVisitor(ctx, targets, operators).visit(node, translator)
    symbols.assert_called_once_with(node, ctx)
    translator.expressions.scalar.assert_not_called()
    targets.store.assert_not_called()


def test_only_names_and_elements_are_augmented(translate):
    with pytest.raises(TranslationError, match="unsupported target for an augmented"):
        translate("a.b += 1")
