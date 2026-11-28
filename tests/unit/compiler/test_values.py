"""The values of the translator alone: expressions, arrays, tuples, Python objects (unit: the
types are mocked)."""

from unigpu.compiler import types as T
from unigpu.compiler.values import (ArrayValue, CExpression, CompileTimeObject, Expr,
                                    PointerArray, ScalarTuple, StaticValue, TupleValue,
                                    VoidCall, VoidValue)

from ..mocks import realizes
from .value_doubles import FLOAT32, INT32, array_type

SHARED = array_type(FLOAT32, 2, T.MemorySpace.SHARED)


def test_each_value_realizes_its_interface():
    assert realizes(CExpression, Expr) and realizes(PointerArray, ArrayValue)
    assert realizes(ScalarTuple, TupleValue) and realizes(CompileTimeObject, StaticValue)
    assert realizes(VoidCall, VoidValue)


def test_a_call_without_value_is_only_code():
    assert VoidCall("barrier()").code == "barrier()"
    assert not isinstance(VoidCall("barrier()"), Expr)


def test_an_expression_with_a_python_value_is_constant():
    one = CExpression("1", INT32, const=1)
    assert one.is_const and not one.weak and not one.lvalue


def test_an_array_reads_its_dimensions_type_and_space_from_its_type():
    array = PointerArray("tile", SHARED)
    assert (array.ndim, array.dtype, array.space) == (2, FLOAT32, T.MemorySpace.SHARED)
    assert array.shape == ()
