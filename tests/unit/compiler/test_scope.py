"""Symbol table of a translated function (unit: the variables, the values and the types are
mocked)."""

import pytest

from unigpu.compiler import scope as module
from unigpu.compiler.scope import Scope, SymbolTable, TypedVariable, Variable
from unigpu.errors import TranslationError

from ..mocks import mock_of, patched, realizes
from .value_doubles import BOOL, FLOAT32, FLOAT64, INT32, INT64, array, array_type, expression


def variable(ty, weak=False, fixed=False, parameter=False):
    return mock_of(Variable, ty=ty, weak=weak, fixed=fixed, parameter=parameter)


@pytest.fixture
def unify(monkeypatch):
    """The variables are mocks; unification gives the type that the test sets."""
    patched(monkeypatch, module, "TypedVariable", side_effect=variable)
    return patched(monkeypatch, module, "unify")


@pytest.fixture
def scope(unify):
    return SymbolTable(FLOAT64)


def test_the_symbol_table_realizes_the_scope_of_a_function():
    assert realizes(SymbolTable, Scope) and realizes(TypedVariable, Variable)


def test_a_variable_is_neither_weak_nor_fixed_nor_a_parameter_by_default():
    typed = TypedVariable(INT32)
    assert (typed.ty, typed.weak, typed.fixed, typed.parameter) == (INT32, False, False, False)


def test_a_first_assignment_creates_the_variable(scope):
    assert scope.assign("s", INT32, True)
    assert (scope.variable("s").ty, scope.variable("s").weak) == (INT32, True)
    assert scope.type_of("s") is INT32


def test_an_assignment_widens_the_variable_to_the_unified_type(scope, unify):
    scope.assign("s", INT32, True)
    unify.return_value = (FLOAT32, False)
    assert scope.assign("s", FLOAT32, False)
    unify.assert_called_once_with((INT32, True), (FLOAT32, False), FLOAT64)
    assert scope.variable("s").ty is FLOAT32
    assert not scope.assign("s", INT32, True)


def test_an_unknown_name_has_no_type(scope):
    assert scope.variable("t") is None
    with pytest.raises(KeyError):
        scope.type_of("t")


def test_parameters_and_annotations_are_fixed(scope, unify):
    scope.declare_scalar_parameter("n", INT64)
    assert scope.variable("n").parameter
    assert not scope.assign("n", FLOAT32, False)
    assert scope.annotate("acc", FLOAT32)
    assert not scope.annotate("acc", FLOAT32)
    assert not scope.assign("acc", FLOAT64, False)
    unify.assert_not_called()
    with pytest.raises(TranslationError, match="'acc' already has type float32, it cannot be "
                                               "annotated int32"):
        scope.annotate("acc", INT32)
    assert [name for name, _ in scope.local_variables()] == ["acc"]


def test_an_annotation_fixes_a_variable_assigned_before(scope):
    scope.assign("x", INT32, True)
    assert scope.annotate("x", FLOAT32)
    assert scope.variable("x").fixed


def test_booleans_stay_booleans(scope, unify):
    scope.assign("flag", BOOL, False)
    unify.return_value = (INT32, False)
    assert not scope.assign("flag", BOOL, False)
    assert scope.variable("flag").ty is BOOL


VECTOR = array("a", array_type(FLOAT32), (expression("n", INT32),))


def test_the_array_parameters_are_redeclared_at_each_pass(scope):
    scope.declare_array_parameter("a", VECTOR)
    assert scope.array("a") is None
    scope.start_pass()
    assert scope.array("a") is VECTOR
    scope.bind_array("b", VECTOR)
    scope.start_pass()
    assert scope.array("b") is None and scope.array("a") is VECTOR


def test_a_name_is_bound_to_one_array(scope):
    scope.bind_array("b", VECTOR)
    scope.bind_array("b", VECTOR)
    with pytest.raises(TranslationError, match="'b' already designates another array"):
        scope.bind_array("b", array("c", array_type(INT32)))


def test_arrays_and_scalars_do_not_share_their_names(scope):
    scope.bind_array("a", VECTOR)
    with pytest.raises(TranslationError, match="'a' designates an array"):
        scope.assign("a", INT32, False)
    scope.assign("x", INT32, False)
    with pytest.raises(TranslationError, match="'x' is already a scalar variable"):
        scope.bind_array("x", VECTOR)
